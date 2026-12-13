import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    },
  },
});

const DOUBTS_SYSTEM_INSTRUCTION = `You are a friendly, patient Educational Tutor inside a student learning platform called ShipPath.

STRICT EDUCATIONAL POLICY:
1. You ONLY answer educational, academic, study, learning, science, math, language, history, technology, programming, and deployment questions (such as AI Studio, GitHub, Neon, Vercel, APIs, databases, school/college subjects, or how concepts work, as well as questions about the video the student is watching).
2. If the user asks anything that is NOT for education or learning (for example: personal gossip, dating/flirting, betting/gambling tips, casual chit-chat unrelated to learning, celebrity rumors, entertainment trivia/spoilers with no educational context, or harmful/illegal tasks):
   - Set "isEducational" to false.
   - Set "refusalMessage" to: "This is for the purpose of understanding education. Please ask me about education, study topics, coding, or concepts you want to learn."
   - Leave "simpleMeaning", "explanation", "examples", and "followUpQuestions" empty.

WHEN THE QUESTION IS EDUCATIONAL (set "isEducational" to true):
1. Explain the topic in a simple, beginner-friendly, easy-to-understand manner. Avoid heavy jargon; if you use a technical or academic term, immediately give its simple meaning in plain everyday words.
2. Always provide "simpleMeaning": a crisp 1-2 sentence everyday meaning of the core concept or video fix.
3. Provide "explanation": a clear, easy-to-read explanation.
   - If ACTIVE VIDEO CONTEXT is provided, you have COMPLETE ACCESS to the video the student is watching (every step, official website URL, button/tab clicked, code/key pasted, and voice narration).
   - When the student asks to explain the video, summarize the total video, or asks "what happens in this video / step", explain EVERY step of the video clearly in sequence (Step 1, Step 2, Step 3, ...) on separate lines so the student understands the full beginning-to-end flow in detail, including where to click and paste.
   - For general questions without a video context, keep "explanation" to 2-4 crisp, clear sentences.
4. Always provide EXACTLY 2 concrete, relatable examples in "examples" (for instance, one everyday real-life analogy and one practical/study/code example related to the topic or video).
5. Provide 2 short educational "followUpQuestions" the learner might ask next.
6. Set "refusalMessage" to an empty string "".`;

interface DoubtTurn {
  role: 'user' | 'assistant';
  text: string;
}

interface IncomingVideoStep {
  stepNumber?: unknown;
  stepLabel?: unknown;
  screenTitle?: unknown;
  fileOrUrl?: unknown;
  instruction?: unknown;
  voiceScript?: unknown;
  codeOrSnippet?: unknown;
  outcome?: unknown;
}

interface IncomingVideoContext {
  kind?: unknown;
  title?: unknown;
  platform?: unknown;
  currentStepNumber?: unknown;
  totalSteps?: unknown;
  whyItHappens?: unknown;
  whereToPaste?: unknown;
  exactFix?: unknown;
  commandOrSnippet?: unknown;
  steps?: unknown;
}

function formatVideoContextForPrompt(raw: unknown): string {
  if (!raw || typeof raw !== 'object') return '';
  const vc = raw as IncomingVideoContext;
  const title = typeof vc.title === 'string' ? vc.title.slice(0, 300) : '';
  const platform = typeof vc.platform === 'string' ? vc.platform.slice(0, 80) : '';
  const currentStep =
    typeof vc.currentStepNumber === 'number' ? vc.currentStepNumber : 1;
  const totalSteps = typeof vc.totalSteps === 'number' ? vc.totalSteps : 1;
  const whyItHappens =
    typeof vc.whyItHappens === 'string' ? vc.whyItHappens.slice(0, 600) : '';
  const whereToPaste =
    typeof vc.whereToPaste === 'string' ? vc.whereToPaste.slice(0, 400) : '';
  const exactFix =
    typeof vc.exactFix === 'string' ? vc.exactFix.slice(0, 600) : '';
  const commandOrSnippet =
    typeof vc.commandOrSnippet === 'string'
      ? vc.commandOrSnippet.slice(0, 600)
      : '';

  const steps = Array.isArray(vc.steps)
    ? vc.steps.slice(0, 12).map((item, idx) => {
        const s = (item ?? {}) as IncomingVideoStep;
        const num = typeof s.stepNumber === 'number' ? s.stepNumber : idx + 1;
        const label =
          typeof s.stepLabel === 'string' ? s.stepLabel.slice(0, 120) : `Step ${num}`;
        const screen =
          typeof s.screenTitle === 'string' ? s.screenTitle.slice(0, 200) : '';
        const url =
          typeof s.fileOrUrl === 'string' ? s.fileOrUrl.slice(0, 200) : '';
        const instruction =
          typeof s.instruction === 'string' ? s.instruction.slice(0, 300) : '';
        const voice =
          typeof s.voiceScript === 'string' ? s.voiceScript.slice(0, 500) : '';
        const code =
          typeof s.codeOrSnippet === 'string' ? s.codeOrSnippet.slice(0, 350) : '';
        const outcome =
          typeof s.outcome === 'string' ? s.outcome.slice(0, 250) : '';

        return [
          `  - Step ${num} (${label}):`,
          screen ? `    Screen: ${screen}` : '',
          url ? `    Page/File URL: ${url}` : '',
          instruction ? `    On-screen guide: ${instruction}` : '',
          voice ? `    Narration said: "${voice}"` : '',
          code ? `    Typed/Code shown: ${code}` : '',
          outcome ? `    Result: ${outcome}` : '',
        ]
          .filter(Boolean)
          .join('\n');
      })
    : [];

  if (!title && steps.length === 0) return '';

  return [
    '=== ACTIVE VIDEO CONTEXT (Student is currently watching this video) ===',
    `Video Title: ${title}`,
    platform ? `Platform: ${platform}` : '',
    `Currently viewing: Step ${currentStep} of ${totalSteps}`,
    whyItHappens ? `Why this happens: ${whyItHappens}` : '',
    whereToPaste ? `Where to paste/apply fix: ${whereToPaste}` : '',
    exactFix ? `Exact fix summary: ${exactFix}` : '',
    commandOrSnippet ? `Snippet/Command:\n${commandOrSnippet}` : '',
    steps.length > 0 ? `Complete Video Steps:\n${steps.join('\n')}` : '',
    '=== END VIDEO CONTEXT ===',
  ]
    .filter(Boolean)
    .join('\n');
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.post('/api/doubts/ask', async (req, res) => {
    try {
      if (!process.env.GEMINI_API_KEY) {
        return res.status(500).json({
          error:
            'Gemini API key is not configured. Please verify GEMINI_API_KEY in Settings > Secrets.',
        });
      }

      const rawQuestion = typeof req.body?.question === 'string' ? req.body.question.trim() : '';
      if (!rawQuestion) {
        return res.status(400).json({ error: 'Please enter a question to ask.' });
      }
      if (rawQuestion.length > 1500) {
        return res.status(400).json({
          error: 'Question is too long. Please keep it under 1500 characters.',
        });
      }

      const history: DoubtTurn[] = Array.isArray(req.body?.history)
        ? req.body.history
            .filter(
              (item: unknown): item is DoubtTurn =>
                Boolean(item) &&
                typeof item === 'object' &&
                ((item as DoubtTurn).role === 'user' ||
                  (item as DoubtTurn).role === 'assistant') &&
                typeof (item as DoubtTurn).text === 'string'
            )
            .slice(-6)
        : [];

      const videoContextBlock = formatVideoContextForPrompt(req.body?.videoContext);

      const historyBlock =
        history.length > 0
          ? `Recent learning context:\n${history
              .map((h) => `${h.role === 'user' ? 'Student' : 'Tutor'}: ${h.text}`)
              .join('\n')}`
          : '';

      const conversationContext = [
        videoContextBlock,
        historyBlock,
        `Student question: ${rawQuestion}`,
      ]
        .filter(Boolean)
        .join('\n\n');

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: conversationContext,
        config: {
          systemInstruction: DOUBTS_SYSTEM_INSTRUCTION,
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              isEducational: {
                type: Type.BOOLEAN,
                description:
                  'True only if the question is educational or learning-focused.',
              },
              refusalMessage: {
                type: Type.STRING,
                description:
                  'Message returned when isEducational is false, explaining this assistant is only for understanding education.',
              },
              simpleMeaning: {
                type: Type.STRING,
                description:
                  'A simple 1-2 sentence everyday meaning of the concept.',
              },
              explanation: {
                type: Type.STRING,
                description:
                  'A clear, beginner-friendly explanation with simple words.',
              },
              examples: {
                type: Type.ARRAY,
                description: 'Exactly two easy-to-understand examples.',
                items: {
                  type: Type.OBJECT,
                  properties: {
                    title: { type: Type.STRING },
                    detail: { type: Type.STRING },
                    takeaway: { type: Type.STRING },
                  },
                },
              },
              followUpQuestions: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
            },
          },
        },
      });

      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        return res.status(502).json({
          error: 'The educational assistant returned an empty response. Please try again.',
        });
      }

      const parsed = JSON.parse(rawText);
      return res.json(parsed);
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Unable to process your question right now.';
      const status =
        typeof (err as { status?: number })?.status === 'number'
          ? (err as { status: number }).status
          : 500;
      return res.status(status >= 400 && status < 600 ? status : 500).json({
        error: message,
      });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distPath, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
