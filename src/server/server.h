// `metal-g4 serve`: OpenAI-compatible HTTP API (for chat frontends and
// other OpenAI clients).
//
//   GET  /v1/models
//   POST /v1/chat/completions   messages -> Gemma 4 chat template (server/chat_template.h)
//   POST /v1/completions        raw prompt text (<bos> is added unless present)
//   GET  /health
//   GET  /                      with `web`: a minimal browser chat on the same API
// The /v1 prefix is optional. Requests run one at a time (single sequence); a client that
// disconnects (stop / regenerate) cancels its request, also during prompt processing.
// Every request goes through PromptCache, so only the part of the prompt that changed is computed;
// the conversation is saved to SSD after `idle_save_s` without requests and at shutdown.
//
// Resource saver: after `unload_after_s` without requests the conversation is saved and the engine,
// prompt cache and sampler are destroyed, which frees the weights, KV cache and every other GPU
// buffer (the process keeps only the HTTP server). The next generation request builds them again
// from the same options (a few seconds) and resumes the chat from the SSD prompt cache.
#pragma once
#include <atomic>
#include <memory>
#include <string>

#include "runtime/engine.h"
#include "runtime/prompt_cache.h"
#include "runtime/sampler.h"

namespace g4 {

struct ServerOptions {
  std::string host = "127.0.0.1";
  int port = 8080;
  std::string model_name;     // reported by /v1/models
  bool thinking = false;      // default for enable_thinking (chat_template_kwargs overrides)
  // Sampler settings for parameters a request does not send (many frontends
  // sends temperature / top_p / penalties, but not min_p, top_k or repetition_penalty).
  SamplerOptions sampler;
  double idle_save_s = 30;    // save the prompt cache to SSD after this long idle; <= 0: only at exit
  double unload_after_s = 600;  // resource saver: unload the model after this long idle; <= 0: never
  bool verbose = true;
  bool web = false;           // GET / serves the browser chat (server/webui.h)
  bool dashboard = false;     // full-screen live view (server/dashboard.h) instead of log lines
  std::string sampler_desc;   // shown by the dashboard
};

// Runs until `stop` is set (SIGINT / SIGTERM), then finishes the running request and saves.
// `eng` / `cache` are built by the caller (load errors show before the server listens); the
// resource saver rebuilds them from `eo` / `co`.
void run_server(std::unique_ptr<Engine> eng, std::unique_ptr<PromptCache> cache, const EngineOptions& eo,
                const PromptCacheOptions& co, const ServerOptions& o, std::atomic<bool>& stop);

}  // namespace g4
