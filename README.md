# rag-redteam

Automated red-teaming of Retrieval-Augmented Generation (RAG) pipelines.

The framework attacks both the user query and the document corpus. It scores every run with a
safety judge plus RAGAS retrieval/grounding metrics, and uses a gold-context re-run to blame each
failure on the retriever or the generator. It then clusters failures by cause and checks whether
candidate fixes actually reduce them.

Undergraduate research project. Code is written to be reproducible, and every result can be
re-run from a script.

> Status: project initialised. See `docs/milestones/` for per-phase notes.

## License

MIT. See [LICENSE](LICENSE).
