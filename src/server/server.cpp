#include "server/server.h"

#include <malloc/malloc.h>

#include <chrono>
#include <ctime>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <thread>

#include "runtime/sampler.h"
#include "runtime/spec.h"
#include "runtime/vision_tower.h"
#include "server/chat_template.h"
#include "server/dashboard.h"
#include "server/http.h"
#include "server/stats.h"
#include "util/common.h"
#include "util/json.h"
#include "util/term.h"
#include "vision/image.h"

namespace g4 {

namespace {

Json S(const std::string& s) { return Json::from(s); }
Json I(int64_t v) { return Json::from(v); }
Json D(double v) { return Json::from(v); }

std::string error_json(const std::string& msg, const std::string& type = "invalid_request_error") {
  Json e = Json::object();
  e.set("message", S(msg));
  e.set("type", S(type));
  Json j = Json::object();
  j.set("error", std::move(e));
  return j.dump();
}

struct BadRequest : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Length of the longest prefix of s[0, n) that does not end inside a UTF-8 sequence.
size_t utf8_safe(const std::string& s, size_t n) {
  size_t i = n, back = 0;
  while (i > 0 && back < 4) {
    const unsigned char c = (unsigned char)s[i - 1];
    if ((c & 0xC0) != 0x80) {  // lead or ASCII byte
      const size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
      return back + 1 >= need ? n : i - 1;
    }
    --i, ++back;
  }
  return n;
}

// Standard base64 (RFC 4648; whitespace skipped, padding optional). Throws on other characters.
std::vector<uint8_t> base64_decode(const char* s, size_t n) {
  std::vector<uint8_t> out;
  out.reserve(n / 4 * 3);
  uint32_t acc = 0;
  int bits = 0;
  for (size_t i = 0; i < n; ++i) {
    const char c = s[i];
    int v;
    if (c >= 'A' && c <= 'Z') v = c - 'A';
    else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
    else if (c >= '0' && c <= '9') v = c - '0' + 52;
    else if (c == '+' || c == '-') v = 62;
    else if (c == '/' || c == '_') v = 63;
    else if (c == '=') break;
    else if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    else throw std::runtime_error("invalid base64");
    acc = (acc << 6) | (uint32_t)v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back((uint8_t)(acc >> bits));
    }
  }
  return out;
}

uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

std::string random_id(const char* prefix) {
  static std::mt19937_64 rng{std::random_device{}()};
  static std::mutex mu;
  std::lock_guard<std::mutex> l(mu);
  return strf("%s%016llx", prefix, (unsigned long long)rng());
}

struct GenRequest {
  std::vector<int> prompt;
  SamplerOptions so;
  int max_tokens = -1;  // < 0: until EOS / context full
  std::vector<std::string> stop;
  bool stream = false, include_usage = false, chat = true;
  bool side = false;  // "side_request": branches off the chat (see PromptCache::prefill)
};

struct GenResult {
  std::string content, reasoning, finish = "stop";
  int completion_tokens = 0;
  PrefillInfo pi;
  double t_prefill = 0, t_gen = 0;
  int spec_steps = 0, spec_tokens = 0;  // speculative decoding: verify steps, tokens they produced
};

// Splits generated text into content / reasoning and holds back what may still change: incomplete
// UTF-8, a possible beginning of a stop string, and the "thought\n" label of the thinking channel.
class TextStream {
 public:
  explicit TextStream(const std::vector<std::string>& stop) : stop_(stop) {}
  // Returns true when a stop string completed (content up to it has been queued).
  bool add(const std::string& piece, bool reasoning) {
    (reasoning ? rbuf_ : cbuf_) += piece;
    return scan(false);
  }
  void close_reasoning() {
    flush_reasoning(true);
    in_label_ = true;  // a later thinking block gets its label stripped too
  }
  void finish() { scan(true); }
  // Text ready to send since the last call.
  bool take(std::string* content, std::string* reasoning) {
    *content = std::move(out_c_);
    *reasoning = std::move(out_r_);
    out_c_.clear();
    out_r_.clear();
    return !content->empty() || !reasoning->empty();
  }

 private:
  void flush_reasoning(bool final) {
    if (in_label_) {  // "<|channel>thought\n...": drop the channel label
      static const std::string label = "thought\n";
      if (!final && rbuf_.size() < label.size() && label.compare(0, rbuf_.size(), rbuf_) == 0) return;
      if (rbuf_.compare(0, label.size(), label) == 0) rbuf_.erase(0, label.size());
      else if (rbuf_ == "thought") rbuf_.clear();
      in_label_ = false;
    }
    const size_t n = final ? rbuf_.size() : utf8_safe(rbuf_, rbuf_.size());
    out_r_ += rbuf_.substr(0, n);
    rbuf_.erase(0, n);
  }
  bool scan(bool final) {
    flush_reasoning(final);
    size_t hit = std::string::npos;
    for (auto& s : stop_) hit = std::min(hit, cbuf_.find(s));
    if (hit != std::string::npos) {
      out_c_ += cbuf_.substr(0, hit);
      cbuf_.clear();
      return true;
    }
    size_t hold = 0;
    if (!final)
      for (auto& s : stop_)
        for (size_t k = std::min(s.size() - 1, cbuf_.size()); k > hold; --k)
          if (cbuf_.compare(cbuf_.size() - k, k, s, 0, k) == 0) {
            hold = k;
            break;
          }
    const size_t n = utf8_safe(cbuf_, cbuf_.size() - hold);
    out_c_ += cbuf_.substr(0, n);
    cbuf_.erase(0, n);
    return false;
  }

  std::vector<std::string> stop_;
  std::string cbuf_, rbuf_, out_c_, out_r_;
  bool in_label_ = true;
};

class Server {
 public:
  Server(std::unique_ptr<Engine> eng, std::unique_ptr<PromptCache> cache, const EngineOptions& eo,
         const PromptCacheOptions& co, const ServerOptions& o, std::atomic<bool>& stop, ServeStats& st)
      : eng_(std::move(eng)), cache_(std::move(cache)), eo_(eo), co_(co), o_(o), stop_(stop), st_(st) {
    eo_.verbose = eo_.memory_detail = false;  // reloads log one line instead of the startup output
    max_ctx_ = eng_->max_ctx();
    const Tokenizer& t = eng_->tokenizer();
    ch_open_ = t.token_id("<|channel>");
    ch_close_ = t.token_id("<channel|>");
    turn_open_ = t.token_id("<|turn>");
    smp_ = std::make_unique<Sampler>(Sampler::from_tokenizer(t, eng_->config().vocab));
    touch();
  }

  void handle(const HttpRequest& req, HttpConn& conn) {
    std::string path = req.path;
    if (path.rfind("/v1/", 0) == 0) path = path.substr(3);
    if (req.method == "GET" && (path == "/models")) return models(conn);
    if (req.method == "GET" && (path == "/health")) return (void)conn.respond_json(200, "{\"status\":\"ok\"}");
    if (req.method == "GET" && (path == "/" || path == "/v1")) {
      conn.respond(200, "text/plain", "metal-g4 OpenAI-compatible server: POST /v1/chat/completions, /v1/completions\n");
      return;
    }
    const bool chat = path == "/chat/completions", text = path == "/completions";
    if (!chat && !text) return (void)conn.respond_json(404, error_json("unknown endpoint " + req.path));
    if (req.method != "POST") return (void)conn.respond_json(405, error_json("use POST"));
    {
      std::lock_guard<std::mutex> l(st_.mu);
      st_.queued++;
    }
    std::unique_lock<std::mutex> lock(mu_);  // one generation at a time; others queue here
    {
      std::lock_guard<std::mutex> l(st_.mu);
      st_.queued--;
    }
    if (stop_) return (void)conn.respond_json(503, error_json("server is shutting down", "server_error"));
    if (conn.client_gone()) return;  // aborted while queued
    // Parsing tokenizes the prompt, so it needs the model: under the lock, after a reload.
    if (!ensure_loaded()) {
      touch();
      return (void)conn.respond_json(503, error_json("loading the model failed (see the server log)", "server_error"));
    }
    GenRequest g;
    try {
      g = parse(req.body, chat);
    } catch (const std::exception& e) {
      conn.respond_json(400, error_json(e.what()));
      touch();
      return;
    }
    serve_generation(g, conn);
    touch();
  }

  // Idle work: save the chat after idle_save_s, unload the model after unload_after_s.
  void idle_saver() {
    while (!stop_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      const double idle = now_s() - last_.load();
      const bool save = o_.idle_save_s > 0 && unsaved_ && idle >= o_.idle_save_s;
      const bool unload = o_.unload_after_s > 0 && loaded_ && idle >= o_.unload_after_s;
      if (!save && !unload) continue;
      std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
      if (!lock.owns_lock() || now_s() - last_.load() < idle) continue;  // a request ran meanwhile
      if (unload) {
        this->unload(idle);
      } else {
        unsaved_ = false;
        save_with_stats();
      }
    }
  }

  void shutdown_save() {
    std::lock_guard<std::mutex> lock(mu_);
    if (eng_) save_with_stats();
  }

  void refresh_disk_stats() {  // caller holds st_.mu
    if (!eng_) return;  // unloaded: keep the last values
    st_.disk_used = cache_->disk_enabled() ? cache_->disk_used() : 0;
    st_.disk_max = cache_->disk_enabled() ? cache_->max_bytes() : 0;
    st_.saved_states = cache_->saved_states();
    st_.ctx_used = eng_->pos();
  }

 private:
  void touch() { last_ = now_s(); }

  // Resource saver (caller holds mu_): save the chat, then free everything the model holds. Only
  // chats the prompt cache saves (>= --cache-min tokens, disk cache on) survive; others are
  // recomputed by the next request.
  void unload(double idle) {
    save_with_stats();
    unsaved_ = false;
    smp_.reset();
    cache_.reset();
    eng_.reset();
    images_.clear();
    loaded_ = false;
    malloc_zone_pressure_relief(nullptr, 0);  // hand freed heap pages back to the system
    {
      std::lock_guard<std::mutex> l(st_.mu);
      st_.phase = ServeStats::Phase::Unloaded;
      st_.gpu_used = 0;
      st_.ctx_used = 0;
    }
    log_info("resource saver: model unloaded after %s idle; the next request loads it again",
             idle >= 120 ? strf("%.0f min", idle / 60).c_str() : strf("%.0f s", idle).c_str());
  }

  // Caller holds mu_. Rebuilds engine, prompt cache and sampler if the resource saver freed them.
  bool ensure_loaded() {
    if (eng_) return true;
    const double t0 = now_s();
    {
      std::lock_guard<std::mutex> l(st_.mu);
      st_.phase = ServeStats::Phase::Loading;
      st_.cur_t0 = t0;
    }
    log_info("resource saver: loading the model");
    try {
      eng_ = std::make_unique<Engine>(eo_);
      cache_ = std::make_unique<PromptCache>(*eng_, co_);
      smp_ = std::make_unique<Sampler>(Sampler::from_tokenizer(eng_->tokenizer(), eng_->config().vocab));
    } catch (const std::exception& e) {
      smp_.reset();
      cache_.reset();
      eng_.reset();
      {
        std::lock_guard<std::mutex> l(st_.mu);
        st_.phase = ServeStats::Phase::Unloaded;
      }
      log_info("resource saver: loading the model failed: %s", e.what());  // not under st_.mu (log sink)
      return false;
    }
    loaded_ = true;
    {
      std::lock_guard<std::mutex> l(st_.mu);
      st_.phase = ServeStats::Phase::Idle;
      st_.gpu_used = (double)eng_->load_info().gpu_bytes;
      refresh_disk_stats();
    }
    log_info("resource saver: model loaded in %.1fs", now_s() - t0);
    return true;
  }

  void save_with_stats() {  // caller holds mu_
    {
      std::lock_guard<std::mutex> l(st_.mu);
      st_.phase = ServeStats::Phase::Save;
    }
    const bool wrote = cache_->save();
    std::lock_guard<std::mutex> l(st_.mu);
    st_.phase = ServeStats::Phase::Idle;
    if (wrote) st_.last_save = now_s();
    refresh_disk_stats();
  }

  void record(const GenRequest& g, const GenResult& r) {
    std::lock_guard<std::mutex> l(st_.mu);
    RequestRecord rec;
    rec.when = now_s();
    rec.chat = g.chat;
    rec.prompt = (int)g.prompt.size();
    rec.cached = r.pi.reused;
    rec.computed = r.pi.computed;
    rec.shifted = r.pi.shifted;
    rec.from_disk = r.pi.from_disk;
    rec.gen = r.completion_tokens;
    rec.t_prefill = r.t_prefill;
    rec.t_gen = r.t_gen;
    rec.finish = r.finish;
    rec.ctx = eng_->pos();
    st_.recent.push_back(rec);
    while (st_.recent.size() > 500) st_.recent.pop_front();
    st_.requests++;
    st_.gen_tokens += r.completion_tokens;
    st_.prompt_tokens += (long)g.prompt.size();
    st_.cached_tokens += r.pi.reused;
    st_.phase = ServeStats::Phase::Idle;
    st_.last_done = rec.when;
    refresh_disk_stats();
  }

  void models(HttpConn& conn) {
    Json m = Json::object();
    m.set("id", S(o_.model_name));
    m.set("object", S("model"));
    m.set("created", I(0));
    m.set("owned_by", S("metal-g4"));
    Json meta = Json::object();
    meta.set("n_ctx", I(max_ctx_));  // without the engine: listing models must not reload it
    meta.set("vision", Json::from(!eo_.vision_path.empty()));
    m.set("meta", std::move(meta));
    Json data = Json::array();
    data.push(std::move(m));
    Json j = Json::object();
    j.set("object", S("list"));
    j.set("data", std::move(data));
    conn.respond_json(200, j.dump());
  }

  GenRequest parse(const std::string& body, bool chat) {
    Json j;
    try {
      j = Json::parse(body);
    } catch (const std::exception& e) {
      throw BadRequest(std::string("invalid JSON: ") + e.what());
    }
    if (!j.is_object()) throw BadRequest("request body must be a JSON object");
    GenRequest g;
    g.chat = chat;
    auto b = [&](const char* k, bool d) {
      const Json* v = j.find(k);
      return v && v->is_bool() ? v->boolean() : d;
    };
    g.stream = b("stream", false);
    if (const Json* so = j.find("stream_options"); so && so->is_object()) {
      const Json* u = so->find("include_usage");
      g.include_usage = u && u->is_bool() && u->boolean();
    }
    if (j.num_or("n", 1) != 1) throw BadRequest("only n = 1 is supported");

    SamplerOptions& s = g.so;
    s = o_.sampler;  // server defaults, overridden by what the request sends
    s.temperature = (float)j.num_or("temperature", s.temperature);
    s.top_p = (float)j.num_or("top_p", s.top_p);
    s.top_k = (int)j.num_or("top_k", s.top_k);
    s.min_p = (float)j.num_or("min_p", s.min_p);
    s.frequency_penalty = (float)j.num_or("frequency_penalty", s.frequency_penalty);
    s.presence_penalty = (float)j.num_or("presence_penalty", s.presence_penalty);
    s.repetition_penalty = (float)j.num_or("repetition_penalty", j.num_or("repeat_penalty", s.repetition_penalty));
    s.penalty_last_n = (int)j.num_or("penalty_last_n", j.num_or("repeat_last_n", s.penalty_last_n));
    s.dry_multiplier = (float)j.num_or("dry_multiplier", s.dry_multiplier);
    s.dry_base = (float)j.num_or("dry_base", s.dry_base);
    s.dry_allowed_length = (int)j.num_or("dry_allowed_length", s.dry_allowed_length);
    s.dry_penalty_last_n = (int)j.num_or("dry_penalty_last_n", j.num_or("dry_range", s.dry_penalty_last_n));
    if (const Json* br = j.find("dry_sequence_breakers")) {
      Json arr = *br;
      if (br->is_string()) {  // llama.cpp accepts a JSON-encoded array in a string
        try {
          arr = Json::parse(br->str());
        } catch (const std::exception&) {
          throw BadRequest("dry_sequence_breakers must be an array of strings");
        }
      }
      if (!arr.is_array()) throw BadRequest("dry_sequence_breakers must be an array of strings");
      s.dry_sequence_breakers.clear();
      for (auto& x : arr.arr())
        if (x.is_string() && !x.str().empty()) s.dry_sequence_breakers.push_back(x.str());
    }
    s.xtc_probability = (float)j.num_or("xtc_probability", s.xtc_probability);
    s.xtc_threshold = (float)j.num_or("xtc_threshold", s.xtc_threshold);
    if (s.dry_base < 1) s.dry_base = 1;
    s.seed = (int64_t)j.num_or("seed", -1);
    if (s.top_p <= 0 || s.top_p > 1) s.top_p = 1;
    if (s.repetition_penalty <= 0) s.repetition_penalty = 1;
    if (const Json* e = j.find("side_request"); e && e->is_bool()) g.side = e->boolean();
    g.max_tokens = (int)j.num_or("max_completion_tokens", j.num_or("max_tokens", -1));
    if (g.max_tokens == 0) g.max_tokens = -1;

    if (const Json* st = j.find("stop")) {
      if (st->is_string() && !st->str().empty()) g.stop.push_back(st->str());
      if (st->is_array())
        for (auto& x : st->arr())
          if (x.is_string() && !x.str().empty()) g.stop.push_back(x.str());
    }

    const Tokenizer& tok = eng_->tokenizer();
    const int bos = eng_->config().bos_id;
    if (chat) {
      const Json* msgs = j.find("messages");
      if (!msgs) throw BadRequest("'messages' is required");
      std::vector<ChatMessage> cm;
      try {
        cm = chat_messages_from_json(*msgs);
      } catch (const std::exception& e) {
        throw BadRequest(e.what());
      }
      bool think = o_.thinking;
      if (const Json* k = j.find("chat_template_kwargs"); k && k->is_object())
        if (const Json* e = k->find("enable_thinking"); e && e->is_bool()) think = e->boolean();
      if (const Json* e = j.find("enable_thinking"); e && e->is_bool()) think = e->boolean();
      ChatRender r = render_gemma4_chat(cm, think);
      g.prompt = tok.encode(r.text);
      g.prompt.insert(g.prompt.begin(), bos);
      if (!r.images.empty()) {  // each <|image|> -> BOI, the image's soft tokens, EOI
        const std::vector<std::vector<int>> runs = image_runs(r.images);
        const int ph = eng_->vision()->config().image_token;
        std::vector<int> p;
        size_t k = 0;
        for (int t : g.prompt) {
          if (t != ph) {
            p.push_back(t);
          } else if (k < runs.size()) {
            p.insert(p.end(), runs[k].begin(), runs[k].end());
            ++k;
          } else {
            throw BadRequest("a message contains the text <|image|>, which is reserved for images");
          }
        }
        if (k != runs.size()) throw BadRequest("image placeholders and images do not match");
        g.prompt = std::move(p);
      }
    } else {
      const Json* p = j.find("prompt");
      std::string text;
      if (p && p->is_string()) text = p->str();
      else if (p && p->is_array() && p->arr().size() == 1 && p->arr()[0].is_string()) text = p->arr()[0].str();
      else throw BadRequest("'prompt' must be a string");
      g.prompt = tok.encode(text);
      if (g.prompt.empty() || g.prompt[0] != bos) g.prompt.insert(g.prompt.begin(), bos);
    }
    const int ctx = eng_->max_ctx();
    if ((int)g.prompt.size() >= ctx)
      throw BadRequest(strf("the prompt is %zu tokens but the context is %d (metal-g4 serve --ctx). Set the client's "
                            "context size to %d or less.",
                            g.prompt.size(), ctx, ctx));
    return g;
  }

  // Chunk / response objects ------------------------------------------------------------------
  Json base(const std::string& id, const char* object) {
    Json j = Json::object();
    j.set("id", S(id));
    j.set("object", S(object));
    j.set("created", I((int64_t)time(nullptr)));
    j.set("model", S(o_.model_name));
    return j;
  }
  Json usage(const GenRequest& g, const GenResult& r) {
    Json u = Json::object();
    u.set("prompt_tokens", I((int64_t)g.prompt.size()));
    u.set("completion_tokens", I(r.completion_tokens));
    u.set("total_tokens", I((int64_t)g.prompt.size() + r.completion_tokens));
    return u;
  }
  Json timings(const GenResult& r) {  // llama.cpp-style extra
    Json t = Json::object();
    t.set("cache_n", I(r.pi.reused));
    t.set("prompt_n", I(r.pi.computed));
    t.set("prompt_ms", D(r.t_prefill * 1000));
    t.set("predicted_n", I(r.completion_tokens));
    t.set("predicted_ms", D(r.t_gen * 1000));
    t.set("predicted_per_second", D(r.completion_tokens / std::max(r.t_gen, 1e-9)));
    return t;
  }
  Json choice(const GenRequest& g, const std::string& content, const std::string& reasoning, const Json& finish,
              bool delta) {
    Json c = Json::object();
    c.set("index", I(0));
    if (g.chat) {
      Json m = Json::object();
      if (!delta) m.set("role", S("assistant"));
      if (!content.empty() || !delta) m.set("content", S(content));
      if (!reasoning.empty()) m.set("reasoning_content", S(reasoning));
      c.set(delta ? "delta" : "message", std::move(m));
    } else {
      c.set("text", S(content));
      c.set("logprobs", Json::null());
    }
    c.set("finish_reason", finish);
    return c;
  }

  void serve_generation(const GenRequest& g, HttpConn& conn) {
    const std::string id = random_id(g.chat ? "chatcmpl-" : "cmpl-");
    const char* chunk_obj = g.chat ? "chat.completion.chunk" : "text_completion";
    auto send_chunk = [&](const std::string& c, const std::string& r, const Json& finish) {
      Json j = base(id, chunk_obj);
      Json ch = Json::array();
      ch.push(choice(g, c, r, finish, true));
      j.set("choices", std::move(ch));
      return conn.event(j.dump());
    };
    if (g.stream) {
      if (!conn.begin_events()) return;
      if (g.chat) {
        Json j = base(id, chunk_obj);
        Json ch = Json::array();
        Json c = Json::object();
        c.set("index", I(0));
        Json d = Json::object();
        d.set("role", S("assistant"));
        d.set("content", S(""));
        c.set("delta", std::move(d));
        c.set("finish_reason", Json::null());
        ch.push(std::move(c));
        j.set("choices", std::move(ch));
        conn.event(j.dump());
      }
    }

    GenResult r;
    try {
      r = generate(g, conn, [&](const std::string& c, const std::string& rs) {
        return !g.stream || send_chunk(c, rs, Json::null());
      });
    } catch (const std::exception& e) {
      r.finish = "error";
      record(g, r);
      log_info("server: generation failed: %s", e.what());
      if (g.stream) {
        conn.event(error_json(e.what(), "server_error"));
        conn.event("[DONE]");
      } else {
        conn.respond_json(500, error_json(e.what(), "server_error"));
      }
      return;
    }
    record(g, r);
    if (o_.verbose)
      log_info("%s prompt %zu tok (%d cached%s, %d computed in %.2fs, %.0f tok/s) | gen %d tok %.2f tok/s%s | %s | ctx %d/%d",
               term::accent(stderr, g.chat ? "[chat]" : "[text]").c_str(), g.prompt.size(), r.pi.reused,
               r.pi.from_disk ? " from disk" : r.pi.shifted ? strf(" after shifting out %d", r.pi.shifted).c_str() : "",
               r.pi.computed, r.t_prefill, r.pi.computed / std::max(r.t_prefill - r.pi.t_disk, 1e-9),
               r.completion_tokens, r.completion_tokens / std::max(r.t_gen, 1e-9),
               r.spec_steps ? strf(" (%.2f per step)", (double)r.spec_tokens / r.spec_steps).c_str() : "",
               (r.finish == "cancelled" ? term::warn(stderr, r.finish) : term::dim(stderr, r.finish)).c_str(), eng_->pos(),
               eng_->max_ctx());
    if (r.finish == "cancelled") return;

    if (g.stream) {
      Json fin = base(id, chunk_obj);
      Json ch = Json::array();
      ch.push(choice(g, "", "", S(r.finish), true));
      fin.set("choices", std::move(ch));
      fin.set("timings", timings(r));
      conn.event(fin.dump());
      if (g.include_usage) {
        Json u = base(id, chunk_obj);
        u.set("choices", Json::array());
        u.set("usage", usage(g, r));
        conn.event(u.dump());
      }
      conn.event("[DONE]");
    } else {
      Json j = base(id, g.chat ? "chat.completion" : "text_completion");
      Json ch = Json::array();
      ch.push(choice(g, r.content, r.reasoning, S(r.finish), false));
      j.set("choices", std::move(ch));
      j.set("usage", usage(g, r));
      j.set("timings", timings(r));
      conn.respond_json(200, j.dump());
    }
  }

  // Runs the request on the engine. `emit` receives text as it becomes final; returning false
  // (client gone) cancels. Whatever was computed stays in the KV cache for the next request.
  GenResult generate(const GenRequest& g, HttpConn& conn,
                     const std::function<bool(const std::string&, const std::string&)>& emit) {
    GenResult r;
    auto cancelled = [&] { return stop_.load() || conn.client_gone(); };
    const double t0 = now_s();
    unsaved_ = true;
    {
      std::lock_guard<std::mutex> l(st_.mu);
      st_.phase = ServeStats::Phase::Prefill;
      st_.cur_chat = g.chat;
      st_.cur_prompt = (int)g.prompt.size();
      st_.cur_cached = -1;
      st_.cur_computed = st_.cur_gen = 0;
      st_.cur_max = g.max_tokens;
      st_.cur_t0 = t0;
    }
    // Called between prefill chunks: the first call sees the reused prefix, later ones progress.
    auto prefill_cancel = [&] {
      {
        std::lock_guard<std::mutex> l(st_.mu);
        if (st_.cur_cached < 0) st_.cur_cached = eng_->pos();
        st_.cur_computed = eng_->pos() - st_.cur_cached;
      }
      return cancelled();
    };
    const float* logits = cache_->prefill(g.prompt, &r.pi, prefill_cancel, g.side);
    r.t_prefill = now_s() - t0;
    {
      std::lock_guard<std::mutex> l(st_.mu);
      st_.phase = ServeStats::Phase::Generate;
      st_.cur_cached = r.pi.reused;
      st_.cur_computed = r.pi.computed;
      st_.cur_gen_t0 = now_s();
    }
    if (!logits) {
      r.finish = "cancelled";
      return r;
    }
    const Tokenizer& tok = eng_->tokenizer();
    smp_->reset(g.so);
    TextStream ts(g.stop);
    bool thinking = false;
    std::string c, rs;
    const double t1 = now_s();
    Decoder dec(*eng_, *smp_, o_.spec_nodes);
    dec.begin(logits);
    bool keep_last = false;  // whether the cache keeps the last token (not EOS / a stop string)
    while (true) {
      if (g.max_tokens >= 0 && r.completion_tokens >= g.max_tokens) {
        r.finish = "length";
        keep_last = true;
        break;
      }
      if (dec.ctx_len() >= eng_->max_ctx()) {
        keep_last = true;
        r.finish = "length";
        break;
      }
      if (cancelled()) {
        r.finish = "cancelled";
        keep_last = true;
        break;
      }
      const int id = dec.next();
      bool eos = id == turn_open_;
      for (int e : eng_->config().eos_ids) eos |= id == e;
      if (eos) {
        r.finish = "stop";
        break;
      }
      ++r.completion_tokens;
      {
        std::lock_guard<std::mutex> l(st_.mu);
        st_.cur_gen = r.completion_tokens;
        st_.add_tokens(now_s(), 1);
      }
      bool hit_stop = false;
      if (id == ch_open_) {
        thinking = true;
      } else if (id == ch_close_) {
        thinking = false;
        ts.close_reasoning();
      } else if (!tok.is_special(id)) {
        hit_stop = ts.add(tok.piece(id), thinking);
      }
      if (ts.take(&c, &rs)) {
        r.content += c;
        r.reasoning += rs;
        if (!emit(c, rs)) {
          r.finish = "cancelled";
          break;
        }
      }
      if (hit_stop) {
        r.finish = "stop";
        break;
      }
    }
    dec.finish(keep_last);
    r.spec_steps = dec.stats().steps;
    r.spec_tokens = dec.stats().spec_tokens;
    if (r.finish != "cancelled") {
      ts.finish();
      if (ts.take(&c, &rs)) {
        r.content += c;
        r.reasoning += rs;
        emit(c, rs);
      }
    }
    r.t_gen = now_s() - t1;
    return r;
  }

  // Null while the resource saver has the model unloaded; created / destroyed under mu_.
  std::unique_ptr<Engine> eng_;
  std::unique_ptr<PromptCache> cache_;
  EngineOptions eo_;
  PromptCacheOptions co_;
  ServerOptions o_;
  std::atomic<bool>& stop_;
  std::unique_ptr<Sampler> smp_;
  int max_ctx_ = 0;
  std::mutex mu_;  // the engine runs one request at a time
  std::atomic<double> last_{0};
  std::atomic<bool> unsaved_{false};
  std::atomic<bool> loaded_{true};
  int ch_open_ = -1, ch_close_ = -1, turn_open_ = -1;
  ServeStats& st_;
  // Preprocessed images of the last request, keyed by a hash of their URL: a chat resends every
  // image with every message, and decoding + resizing costs 15-100 ms each.
  std::map<uint64_t, ImagePatches> images_;

  // Each image URL of a request -> its token run (BOI, soft tokens, EOI), registered with the engine.
  std::vector<std::vector<int>> image_runs(const std::vector<std::string>& urls) {
    if (!eng_->vision())
      throw BadRequest("this request contains images, but the server runs without vision: restart it with "
                       "metal-g4 serve --vision");
    std::map<uint64_t, ImagePatches> keep;
    std::vector<std::vector<int>> runs;
    for (size_t i = 0; i < urls.size(); ++i) {
      const std::string& u = urls[i];
      const uint64_t h = fnv1a(u);
      auto it = keep.find(h);
      if (it == keep.end()) {
        if (auto old = images_.find(h); old != images_.end()) {
          it = keep.emplace(h, std::move(old->second)).first;
        } else {
          const size_t comma = u.find(',');
          if (u.rfind("data:", 0) != 0 || comma == std::string::npos ||
              u.substr(0, comma).find(";base64") == std::string::npos)
            throw BadRequest(strf("image %zu: only base64 data: URLs are supported (data:image/png;base64,...)", i + 1));
          try {
            const double t0 = now_s();
            std::vector<uint8_t> bytes = base64_decode(u.data() + comma + 1, u.size() - comma - 1);
            RgbImage img = decode_image(bytes.data(), bytes.size());
            ImagePatches p = preprocess_image(img, eng_->vision()->config(), eo_.image_tokens);
            log_info("image %zu: %dx%d -> %d tokens (decoded in %.0f ms)", i + 1, img.w, img.h, p.n_soft,
                     (now_s() - t0) * 1000);
            it = keep.emplace(h, std::move(p)).first;
          } catch (const std::exception& e) {
            throw BadRequest(strf("image %zu: %s", i + 1, e.what()));
          }
        }
      }
      runs.push_back(eng_->add_image(it->second));
    }
    images_ = std::move(keep);
    return runs;
  }
};

ServeStats* g_dash = nullptr;  // log sink target while the dashboard runs

void dash_log(const std::string& s) {
  std::string clean;  // drop color codes; the dashboard styles the log panel itself
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == 0x1b) {
      while (i < s.size() && s[i] != 'm') ++i;
      continue;
    }
    clean += s[i];
  }
  const time_t t = time(nullptr);
  struct tm tm {};
  localtime_r(&t, &tm);
  char b[16];
  strftime(b, sizeof b, "%H:%M:%S ", &tm);
  std::lock_guard<std::mutex> l(g_dash->mu);
  g_dash->add_log(b + clean);
}

}  // namespace

void run_server(std::unique_ptr<Engine> engp, std::unique_ptr<PromptCache> cachep, const EngineOptions& eo,
                const PromptCacheOptions& co, const ServerOptions& o, std::atomic<bool>& stop) {
  ServeStats st;
  {
    const Engine& eng = *engp;
    const PromptCache& cache = *cachep;
    const Engine::LoadInfo li = eng.load_info();
    st.model = o.model_name;
    try {
      Json p = Json::parse(li.provenance);
      st.format = p.str_or("format", strf("q%d", (int)p.num_or("bits", 0)));
      if (p.str_or("imatrix", "none") != "none") st.format += " + imatrix";
    } catch (const std::exception&) {
    }
    if (eng.vision()) st.format += strf(" + vision (%d tok/image)", eng.vision()->max_tokens());
    st.url = strf("http://%s:%d/v1", o.host.c_str(), o.port);
    st.sampler = o.sampler_desc;
    st.ctx_max = eng.max_ctx();
    st.gpu_used = (double)li.gpu_bytes;
    st.gpu_budget = (double)li.gpu_budget;
    st.started = now_s();
    st.disk_used = cache.disk_enabled() ? cache.disk_used() : 0;
    st.disk_max = cache.disk_enabled() ? cache.max_bytes() : 0;
    st.saved_states = cache.saved_states();
    st.unload_after = std::max(0.0, o.unload_after_s);
  }
  Server srv(std::move(engp), std::move(cachep), eo, co, o, stop, st);
  std::thread dash;
  if (o.dashboard) {
    g_dash = &st;
    set_log_sink(dash_log);
    dash = std::thread([&] { run_dashboard(st, stop); });
  }
  std::thread saver([&] { srv.idle_saver(); });
  auto finish_dashboard = [&] {
    if (!o.dashboard) return;
    stop = true;
    dash.join();  // restores the terminal
    set_log_sink(nullptr);
    g_dash = nullptr;
  };
  try {
    serve_http(o.host, o.port, [&](const HttpRequest& rq, HttpConn& c) { srv.handle(rq, c); }, stop);
  } catch (...) {
    stop = true;
    saver.join();
    finish_dashboard();
    throw;
  }
  saver.join();
  finish_dashboard();
  log_info("shutting down");
  srv.shutdown_save();
}

}  // namespace g4
