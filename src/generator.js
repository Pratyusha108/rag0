// two generation modes:
// 1. WebGPU available -> load SmolLM via WebLLM, generate real answers
// 2. no WebGPU -> construct answers from retrieved chunks directly
// template mode is honestly decent for a curated knowledge base

export class Generator {
  constructor() {
    this.engine = null;
    this.mode = 'template';
    this.ready = false;
  }

  async init(onProgress) {
    const hasWebGPU = await this._checkWebGPU();

    if (!hasWebGPU) {
      this.mode = 'template';
      this.ready = true;
      return 'template';
    }

    // WebGPU works -- try loading the LLM
    // SmolLM2-135M is tiny (~200MB) but surprisingly coherent for short answers
    try {
      const { CreateMLCEngine } = await import(
        /* webpackIgnore: true */
        'https://esm.run/@mlc-ai/web-llm'
      );

      this.engine = await CreateMLCEngine('SmolLM2-135M-Instruct-q4f16_1-MLC', {
        initProgressCallback: onProgress || (() => {})
      });

      this.mode = 'llm';
      this.ready = true;
      return 'llm';
    } catch (err) {
      // WebLLM can fail for all sorts of reasons -- shader compilation,
      // GPU memory, model download. template mode still gives good answers.
      console.warn('WebLLM failed, using template mode:', err.message);
      this.mode = 'template';
      this.ready = true;
      return 'template';
    }
  }

  async generate(question, chunks) {
    if (chunks.length === 0) {
      return {
        answer: "I don't have information about that in my knowledge base. Try asking about my projects, skills, experience, or education.",
        mode: this.mode
      };
    }

    if (this.mode === 'llm' && this.engine) {
      return this._llmGenerate(question, chunks);
    }

    return this._templateGenerate(question, chunks);
  }

  async _llmGenerate(question, chunks) {
    const context = chunks
      .map((c, i) => `[${i + 1}] ${c.document.content}`)
      .join('\n\n');

    const resp = await this.engine.chat.completions.create({
      messages: [
        {
          role: 'system',
          content: 'You are answering questions about a data scientist\'s portfolio. Use ONLY the provided context. Be concise and direct. Write in first person where appropriate.'
        },
        {
          role: 'user',
          content: `Context:\n${context}\n\nQuestion: ${question}`
        }
      ],
      max_tokens: 300,
      temperature: 0.3
    });

    return {
      answer: resp.choices[0].message.content.trim(),
      mode: 'llm'
    };
  }

  _templateGenerate(question, chunks) {
    // for a curated KB, the top chunk usually answers the question directly
    // multiple high-scoring chunks get merged when the query is broad
    if (chunks.length === 1 || chunks[1].score < 0.35) {
      return { answer: chunks[0].document.content, mode: 'template' };
    }

    const merged = chunks
      .filter(c => c.score > 0.3)
      .map(c => c.document.content)
      .join('\n\n');

    return { answer: merged, mode: 'template' };
  }

  async _checkWebGPU() {
    if (!navigator.gpu) return false;
    try {
      const adapter = await navigator.gpu.requestAdapter();
      return !!adapter;
    } catch {
      return false;
    }
  }
}
