const express = require("express");
const path = require("path");
require("dotenv").config();
const { GoogleGenerativeAI } = require("@google/generative-ai");
const { pipeline } = require("@xenova/transformers");

const app = express();
const port = 3000;

// Load Gemini API key
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

// Serve frontend
app.use(express.static("public"));
app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, "public", "login.html"));
});
app.use(express.json());

// ---- Models used across the 4 stages ----
const SUMMARY_MODEL = "gemini-flash-latest";       // Stage 1: functional summary
const TRANSFORM_MODEL = "gemini-flash-latest";     // Stage 2: code transformation
const VALIDATOR_MODEL = "gemini-flash-latest";     // Stage 3: semantic validation (logic check)
const EMBEDDING_MODEL_LOCAL = "Xenova/all-MiniLM-L6-v2"; // Stage 1 & 3: real local semantic vectors

console.log("USING MODEL:", SUMMARY_MODEL);

// Confidence threshold below which we flag a possible semantic drift
const SIMILARITY_THRESHOLD = 0.80;

// ----------------------------------------------------------------
// Local embedding pipeline — loaded once and reused (lazy singleton).
// Runs entirely on your machine, no API key, no quota, no network
// dependency after the first model download.
// ----------------------------------------------------------------
let embedderInstance = null;
async function getEmbedder() {
  if (!embedderInstance) {
    console.log("Loading local embedding model (first run downloads ~90MB, then cached)...");
    embedderInstance = await pipeline("feature-extraction", EMBEDDING_MODEL_LOCAL);
    console.log("Local embedding model ready.");
  }
  return embedderInstance;
}

// ----------------------------------------------------------------
// Helper: get a real semantic embedding vector for a piece of text
// ----------------------------------------------------------------
async function getEmbedding(text) {
  const embedder = await getEmbedder();
  const output = await embedder(text, { pooling: "mean", normalize: true });
  return Array.from(output.data); // Float32Array -> plain array
}

// ----------------------------------------------------------------
// Helper: cosine similarity between two equal-length vectors
// ----------------------------------------------------------------
function cosineSimilarity(vecA, vecB) {
  let dot = 0, magA = 0, magB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dot += vecA[i] * vecB[i];
    magA += vecA[i] * vecA[i];
    magB += vecB[i] * vecB[i];
  }
  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

// ----------------------------------------------------------------
// Helper: strip markdown fences from model output
// ----------------------------------------------------------------
function cleanCodeOutput(text) {
  if (!text) return "";
  return text
      .replace(/^```[a-zA-Z]*\n?/gm, "")
      .replace(/```$/gm, "")
      .trim();
}

// ==================================================================
// STAGE 1 — GEMINI FLASH: Functional Summary + Original Semantic Vector
// ==================================================================
async function generateFunctionalSummary(code, sourceLang) {
  const model = genAI.getGenerativeModel({
    model: SUMMARY_MODEL,
    generationConfig: { maxOutputTokens: 220 },
  });
  const prompt = `
You are analyzing ${sourceLang} source code.
Describe ONLY its functional behavior: inputs, outputs, side effects, control flow,
and edge cases. Do not describe syntax or style. Be precise and concise (max 150 words).

Code:
${code}
  `;
  const response = await model.generateContent(prompt);
  const summary = response.response.text().trim();

  // Real semantic vector, computed locally
  const vector = await getEmbedding(summary);

  return { summary, vector };
}

// ==================================================================
// STAGE 2 — GEMINI PRO: Code Transformation
// ==================================================================
async function transformCode(code, sourceLang, targetLang, functionalSummary) {
  const model = genAI.getGenerativeModel({ model: TRANSFORM_MODEL });
  const prompt = `
TRANSLATE CODE ONLY.
Convert the following ${sourceLang} code to ${targetLang}.

You MUST preserve this exact functional behavior:
${functionalSummary}

Rules:
- No explanation, no markdown, no backticks.
- Preserve inputs, outputs, side effects, and error behavior exactly.
- Only change syntax/idioms required for the target language.

Code:
${code}
  `;
  const response = await model.generateContent(prompt);
  return cleanCodeOutput(response.response.text());
}

// ==================================================================
// STAGE 3 — GEMINI PRO + LOCAL EMBEDDINGS: Semantic Preservation Validator
// ==================================================================
async function validateSemanticPreservation(transformedCode, targetLang, originalSummary, originalVector) {
  const model = genAI.getGenerativeModel({
    model: VALIDATOR_MODEL,
    generationConfig: { maxOutputTokens: 220 },
  });

  // 3a. Generate a new functional summary from the transformed code
  const summaryPrompt = `
You are analyzing ${targetLang} source code.
Describe ONLY its functional behavior: inputs, outputs, side effects, control flow,
and edge cases. Do not describe syntax or style. Be precise and concise (max 150 words).

Code:
${transformedCode}
  `;
  const summaryResponse = await model.generateContent(summaryPrompt);
  const newSummary = summaryResponse.response.text().trim();

  // 3b & 3d run concurrently — neither depends on the other's result,
  // only on newSummary, so no need to wait for one before starting the other.
  const comparisonPrompt = `
Compare these two functional behavior descriptions of the same program,
written for two different languages. Answer with a single line:
"CONSISTENT" if they describe the same behavior (same inputs/outputs/side effects/edge cases),
or "INCONSISTENT: <short reason>" if they differ in any meaningful way.

Original behavior:
${originalSummary}

Transformed behavior:
${newSummary}
  `;

  const [newVector, comparisonResponse] = await Promise.all([
    getEmbedding(newSummary),
    model.generateContent(comparisonPrompt),
  ]);

  // 3c. Cosine similarity between original and new semantic vectors
  // (Sc = Vorig . Vnew / (||Vorig|| * ||Vnew||), exactly as in Algorithm 3)
  const similarity = cosineSimilarity(originalVector, newVector);
  const similarityScore = Math.max(0, Math.min(1, similarity));

  const comparisonResult = comparisonResponse.response.text().trim();
  const logicConsistent = comparisonResult.toUpperCase().startsWith("CONSISTENT");

  // 3e. Aggregate cosine similarity + logic consistency into a single
  // confidence score (0-100), per Algorithm 3 Step 6.
  // Weighting: 60% vector similarity, 40% logic-consistency check
  const logicScore = logicConsistent ? 1 : 0;
  const confidenceScore = Math.round((0.6 * similarityScore + 0.4 * logicScore) * 100);

  return {
    newSummary,
    similarity: Number(similarityScore.toFixed(4)),
    logicConsistent,
    comparisonResult,
    confidenceScore,
    passed: confidenceScore >= SIMILARITY_THRESHOLD * 100,
  };
}

// ==================================================================
// STAGE 4 — LOCALHOST API: Output Processing / Orchestration
// ==================================================================
app.post("/translate", async (req, res) => {
  const { code, sourceLang, targetLang } = req.body;

  if (!code || !sourceLang || !targetLang) {
    return res.status(400).json({ error: "code, sourceLang, and targetLang are required." });
  }

  try {
    // Stage 1
    console.log("Stage 1: generating functional summary + semantic vector (Gemini Flash + local embeddings)...");
    const { summary: originalSummary, vector: originalVector } =
        await generateFunctionalSummary(code, sourceLang);

    // Stage 2
    console.log("Stage 2: transforming code (Gemini Pro)...");
    const translatedCode = await transformCode(code, sourceLang, targetLang, originalSummary);

    // Stage 3
    console.log("Stage 3: validating semantic preservation (Gemini Pro + local embeddings)...");
    const validation = await validateSemanticPreservation(
        translatedCode,
        targetLang,
        originalSummary,
        originalVector
    );

    // Stage 4 — structure the final response
    return res.json({
      translatedCode,
      modelUsed: TRANSFORM_MODEL,
      functionalSummary: originalSummary,
      validation: {
        confidenceScore: validation.confidenceScore,
        vectorSimilarity: validation.similarity,
        logicConsistent: validation.logicConsistent,
        comparisonNote: validation.comparisonResult,
        passed: validation.passed,
      },
    });
  } catch (err) {
    console.error("Pipeline error:", err);
    return res.status(500).json({
      error: "Translation pipeline failed.",
      details: err.message,
    });
  }
});

// Start Server
app.listen(port, () => {
  console.log(`Server running at http://localhost:${port}`);
});