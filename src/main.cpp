// metal-g4 — single-user inference engine for Gemma 4 31B (CLI).
#include <algorithm>
#include <atomic>
#include <mach-o/dyld.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <iostream>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "convert/convert.h"
#include "convert/quant_eval.h"
#include "model/drafter.h"
#include "model/format.h"
#include "model/imatrix.h"
#include "model/vision.h"
#include "convert/hf.h"
#include "runtime/engine.h"
#include "runtime/mtp_cpu.h"
#include "runtime/prompt_cache.h"
#include "runtime/sampler.h"
#include "runtime/spec.h"
#include "runtime/vision_tower.h"
#include "server/chat_template.h"
#include "server/server.h"
#include "util/json.h"
#include "util/term.h"
#include "util/common.h"
#include "vision/image.h"

using namespace g4;

namespace {

struct Args {
  std::vector<std::string> pos;
  std::map<std::string, std::string> kv;
  std::set<std::string> soft;  // given only between --defaults-all / --defaults-end (start.sh's [all])
  bool flag(const std::string& k) const { return kv.count(k) != 0; }
  std::string get(const std::string& k, const std::string& d = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
  int geti(const std::string& k, int d) const { return flag(k) ? std::stoi(get(k)) : d; }
  float getf(const std::string& k, float d) const { return flag(k) ? std::stof(get(k)) : d; }
};

Args parse(int argc, char** argv, int start) {
  static const char* boolean[] = {"--no-qat", "--legacy-quant", "--yes", "--verbose", "--help", "-h", "--dashboard", "-i", "--quiet", "--raw", "--think", "--decode", "--all", "--no-checkpoint", "--via-disk", "--cache", "--no-vision"};
  Args a;
  bool soft = false;
  for (int i = start; i < argc; ++i) {
    std::string s = argv[i];
    if (s == "--defaults-all" || s == "--defaults-end") {
      soft = s == "--defaults-all";
      continue;
    }
    if (s.size() > 1 && s[0] == '-') {
      if (soft) a.soft.insert(s);
      else a.soft.erase(s);
    }
    if (s == "--vision") {  // optional value: a .g4v path or name; bare = find the model's own
      const bool val = i + 1 < argc && argv[i + 1][0] != '-' &&
                       (std::string(argv[i + 1]).ends_with(".g4v") || std::filesystem::exists(argv[i + 1]) ||
                        std::filesystem::exists(data_path(std::string("models/") + argv[i + 1] + ".g4v")));
      a.kv[s] = val ? argv[++i] : "1";
    } else if (s.size() > 1 && s[0] == '-') {
      bool is_bool = false;
      for (auto* b : boolean) is_bool |= s == b;
      if (is_bool || i + 1 >= argc || strcmp(argv[i + 1], "--defaults-end") == 0) a.kv[s] = "1";
      else a.kv[s] = argv[++i];
    } else {
      a.pos.push_back(s);
    }
  }
  return a;
}

int parse_bits(const std::string& q) {
  G4_CHECK(q.size() == 2 && (q[0] == 'q' || q[0] == 'Q'), "quant level must look like q4/q5/q6/q8, got %s",
           q.c_str());
  return q[1] - '0';
}

// ---- accepted options per command ----
// Anything else is an error, except flags from start.sh's [all] section (Args::soft), which a command
// that doesn't use them drops silently. Keep in sync with the a.flag / a.get calls and the help text.
const std::vector<std::string> kSampler = {"--temp", "--top-k", "--top-p", "--min-p", "--rep-pen", "--seed", "--dry",
                                           "--dry-base", "--dry-allowed", "--dry-last-n", "--xtc", "--xtc-threshold"};
const std::vector<std::string> kEngine = {"-m", "--ctx", "--kv", "--chunk", "--no-checkpoint", "--vision",
                                          "--image-tokens", "--verbose", "--quiet"};
const std::vector<std::string> kCache = {"--cache-size", "--cache-dir", "--cache-min"};
const std::vector<std::string> kSpec = {"--drafter", "--spec-nodes", "--no-spec"};

std::vector<std::string> cmd_options(const std::string& cmd) {
  auto cat = [](std::initializer_list<std::vector<std::string>> parts) {
    std::vector<std::string> v;
    for (auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
  };
  if (cmd == "serve")
    return cat({kEngine, kCache, kSampler, kSpec,
                {"--host", "--port", "--think", "--idle-save", "--unload-after", "--dashboard"}});
  if (cmd == "run")
    return cat({kEngine, kCache, kSampler, kSpec, {"-i", "-p", "-f", "-n", "--image", "--raw", "--think"}});
  if (cmd == "bench") return cat({kEngine, kCache, {"--prompt", "--gen", "--verify"}});
  if (cmd == "spec-check") return cat({kEngine, {"--drafter", "--ids"}});
  if (cmd == "mtp-eval")
    return cat({kEngine, kSampler, {"-p", "-f", "-n", "--system", "--drafter", "--k", "--draft-cost"}});
  if (cmd == "logits")
    return cat({kEngine, kCache,
                {"--ids", "-o", "--decode", "--all", "--verify", "--from", "--warm", "--reply", "--via-disk", "--image"}});
  if (cmd == "ppl") return cat({kEngine, {"-f", "--max-tokens", "--raw"}});
  if (cmd == "calib") return cat({kEngine, {"-f", "-o", "--window"}});
  if (cmd == "convert")
    return {"-o", "--quant", "--group", "--embed-quant", "--override", "--no-qat", "--imatrix", "--legacy-quant",
            "--no-vision"};
  if (cmd == "convert-vision" || cmd == "convert-drafter") return {"-o"};
  if (cmd == "quant-alloc") return {"--imatrix", "--budget", "--rows"};
  if (cmd == "quant-eval") return {"--imatrix", "--layers", "--rows"};
  if (cmd == "rm") return {"--cache", "--cache-dir", "--yes"};
  if (cmd == "tokenize") return {"-m", "--tokenizer"};
  if (cmd == "preprocess") return {"--image-tokens", "-o"};
  if (cmd == "vision-features") return cat({kEngine, {"--image", "--runs", "-o"}});
  if (cmd == "chat-template") return {"--messages", "--think"};
  if (cmd == "info" || cmd == "models") return {};
  return {"*"};  // unknown command: reported by the dispatcher
}

int edit_distance(const std::string& a, const std::string& b) {
  std::vector<int> d(b.size() + 1);
  for (size_t j = 0; j <= b.size(); ++j) d[j] = (int)j;
  for (size_t i = 1; i <= a.size(); ++i) {
    int prev = d[0];
    d[0] = (int)i;
    for (size_t j = 1; j <= b.size(); ++j) {
      const int cur = d[j];
      d[j] = std::min({d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])});
      prev = cur;
    }
  }
  return d[b.size()];
}

void check_options(const std::string& cmd, Args& a) {
  const std::vector<std::string> ok = cmd_options(cmd);
  if (ok.size() == 1 && ok[0] == "*") return;
  for (auto it = a.kv.begin(); it != a.kv.end();) {
    const std::string& k = it->first;
    if (k == "--help" || k == "-h" || std::find(ok.begin(), ok.end(), k) != ok.end()) {
      ++it;
      continue;
    }
    if (a.soft.count(k)) {  // from defaults.conf [all]: not for this command
      it = a.kv.erase(it);
      continue;
    }
    std::string best;
    int bd = 3;
    for (auto& o : ok)
      if (int d = edit_distance(k, o); d < bd) bd = d, best = o;
    throw std::runtime_error(strf("unknown option '%s' for 'metal-g4 %s'%s. See metal-g4 help %s.", k.c_str(), cmd.c_str(),
                                  best.empty() ? "" : strf(" (did you mean %s?)", best.c_str()).c_str(), cmd.c_str()));
  }
}

// ---- help ----
struct CmdHelp {
  const char* name;
  const char* group;
  const char* summary;
  const char* details;  // usage + options, shown by `metal-g4 help <command>`
};

const CmdHelp kCmds[] = {
    {"serve", "Chat", "OpenAI-compatible server for chat frontends",
     "metal-g4 serve -m MODEL [options]\n\n"
     "  --host HOST, --port N      listen address (127.0.0.1, 8080; 0.0.0.0 exposes it, no authentication)\n"
     "  --think                    thinking block on by default (requests can override)\n"
     "  --idle-save S              save the chat to SSD after S idle seconds (30; <= 0: only at exit)\n"
     "  --unload-after MIN         resource saver: free the model and all its memory after MIN idle\n"
     "                             minutes (10; 0 = never); the next request reloads it (a few seconds)\n"
     "                             and resumes the chat from the SSD prompt cache\n"
     "  --temp --top-k --top-p --min-p --rep-pen --dry* --xtc*\n"
     "                             sampler defaults for parameters a request does not send\n"
     "  --quiet                    no per-request log line\n"
     "  --dashboard                full-screen live view (speed graph, gauges, requests, log); q quits\n"
     "  plus the engine options (metal-g4 help engine)\n\n"
     "Clients: OpenAI-compatible Chat Completions, endpoint http://127.0.0.1:8080/v1,\n"
     "context size <= --ctx. Ctrl-C finishes the running request and saves the chat."},
    {"run", "Chat", "chat or complete in the terminal",
     "metal-g4 run -m MODEL (-i | -p PROMPT | -f FILE) [options]\n\n"
     "  -i                         interactive chat (empty line, Ctrl-D or Ctrl-C to quit)\n"
     "  -p TEXT, -f FILE           one prompt\n"
     "  --image A.png[,B.jpg]      images placed before the (first) prompt's text; needs --vision\n"
     "                             (in -i: /image PATH attaches a photo to the next message)\n"
     "  --drafter REPO|DIR         speculative decoding (see metal-g4 help engine; in -i: /spec toggles it)\n"
     "  -n N                       max new tokens per turn (512)\n"
     "  --raw                      no chat template (<|image|> in the text places the images)\n"
     "  --think                    enable thinking; thoughts are shown dimmed on stderr\n"
     "  --temp 1.0 --top-k 64 --top-p 0.95 --min-p 0 --rep-pen 1 --seed N\n"
     "  --dry 0 --dry-base 1.75 --dry-allowed 2 --dry-last-n -1 --xtc 0 --xtc-threshold 0.1\n"
     "  plus the engine options (metal-g4 help engine)"},
    {"convert", "Models", "download a Hugging Face model and quantize it into models/",
     "metal-g4 convert ORG/REPO[@REV] | DIR [options]\n\n"
     "  -o FILE                    output (models/<repo>-<quant>.g4m)\n"
     "  --quant q4k|q4|q5|q6|q8    weight format (q4); q4k = 4-bit super-blocks, best at 4.5 bits\n"
     "  --imatrix FILE             activation statistics from metal-g4 calib (activation-aware rounding)\n"
     "  --override SPEC            per-tensor bits, e.g. down=q6,o@0-3=q5 (from metal-g4 quant-alloc)\n"
     "  --group 32|64|128          scale group size; --embed-quant qN; --no-qat; --legacy-quant\n"
     "  --no-vision                don't write the vision tower (models/<repo>.g4v, ~0.65 GB)\n\n"
     "Downloads resume into cache/hf/; gated repos need $HF_TOKEN. A repo with a vision tower also\n"
     "gets models/<repo>.g4v (image input), unless it is already there."},
    {"convert-vision", "Models", "convert only the vision tower (image input) into models/",
     "metal-g4 convert-vision ORG/REPO[@REV] | DIR [-o FILE.g4v]\n\n"
     "Writes models/<repo>.g4v (q8, ~0.65 GB). Finetunes usually keep Google's tower unchanged; for one\n"
     "without a tower, convert google/gemma-4-31B-it's and pass it with --vision FILE."},
    {"convert-drafter", "Models", "convert a Gemma 4 assistant (MTP) drafter for --drafter",
     "metal-g4 convert-drafter ORG/REPO[@REV] | DIR [-o FILE.g4d]\n\n"
     "Writes models/<repo>.g4d (q4, ~0.25 GB): --drafter <repo or name> then loads it instead of\n"
     "quantising the 0.9 GB download at every start. The download in cache/hf can be deleted after."},
    {"models", "Models", "list models, vision towers, drafters, downloads and cache use", "metal-g4 models"},
    {"rm", "Models", "delete a model (and its saved chats), a download, or saved chats only",
     "metal-g4 rm MODEL | VISION.g4v | DRAFTER.g4d | ORG/REPO [--yes]\n"
     "metal-g4 rm --cache [MODEL] [--cache-dir DIR] [--yes]\n\n"
     "  --cache                    delete only saved chats (SSD prompt cache): of MODEL, or of all models\n\n"
     "Lists what will be deleted with sizes and asks for confirmation unless --yes is given.\n"
     "Stop metal-g4 serve first: it saves the current chat again on exit."},
    {"info", "Models", "provenance and quantization mix of a model", "metal-g4 info MODEL | VISION.g4v | DRAFTER.g4d"},
    {"calib", "Quantization", "record activation statistics for --imatrix",
     "metal-g4 calib -m MODEL -f TEXT[,TEXT...] -o STATS.g4im [--window 4096]\n\n"
     "Run on a high-precision conversion (q8) with text like your use (chat-formatted + prose);\n"
     "~15K tokens is enough. A literal <bos> starts a new document. Replies your model wrote itself\n"
     "are best."},
    {"quant-alloc", "Quantization", "per-tensor precisions under a size budget",
     "metal-g4 quant-alloc ORG/REPO --imatrix STATS.g4im --budget 0.5G [--rows 256]\n\n"
     "Prints the convert flags (--quant q4k --override ...) that spend the budget where they reduce\n"
     "the activation-weighted error the most."},
    {"quant-eval", "Quantization", "compare 4-bit formats on sampled matrices",
     "metal-g4 quant-eval ORG/REPO --imatrix STATS.g4im [--layers 0,15,30,45,59] [--rows 512]"},
    {"bench", "Development", "prefill and decode speed",
     "metal-g4 bench -m MODEL [--prompt 512] [--gen 128] [--verify 16] [engine options]\n\n"
     "--verify N: GPU time of 1..N-token forwards at depth --prompt (speculative verification cost)."},
    {"spec-check", "Development", "check speculative decoding against the plain paths",
     "metal-g4 spec-check -m MODEL --drafter REPO|DIR --ids \"2 105 ...\" [--kv f16] [engine options]\n\n"
     "GPU drafter vs the CPU reference, a draft tree vs the same paths as plain chunks, and the cache\n"
     "after accepting a branch vs plain decoding. With --kv f16 expect KL <= ~3e-4, same top-1."},
    {"mtp-eval", "Development", "measure MTP drafter acceptance (prototype)",
     "metal-g4 mtp-eval -m MODEL (-p TEXT | -f PROMPTS) [--drafter NeuR0mancR/Scotoma-2-31B-MTP] [--k 4]\n"
     "          [-n 256] [--system TEXT] [--draft-cost 0.03] [sampler options]\n\n"
     "Generates as usual and runs a Gemma 4 assistant drafter (CPU, fp32) teacher-forced on the reply;\n"
     "prints per-depth acceptance and the projected speculative-decoding speedup.\n"
     "-f: one user message per line (\\n = newline)."},
    {"logits", "Development", "dump logits for validation",
     "metal-g4 logits -m MODEL --ids \"2 105 ...\" -o OUT [--decode | --all | --verify N] [--from K]\n"
     "          [--warm IDS [--reply IDS] [--via-disk]]   (prompt-cache checks)\n"
     "          [--vision --image A.png[,B.png]]   each <|image|> id (258880) in --ids becomes\n"
     "                                             BOI + the next image's soft tokens + EOI"},
    {"ppl", "Development", "perplexity of a text file (base models)", "metal-g4 ppl -m MODEL -f FILE [--max-tokens N]"},
    {"tokenize", "Development", "token ids of a text",
     "metal-g4 tokenize (-m MODEL | --tokenizer tokenizer.json) TEXT"},
    {"preprocess", "Development", "image preprocessing as the vision tower sees it",
     "metal-g4 preprocess IMAGE [--image-tokens 280] [-o OUT.bin]\n\n"
     "Prints the patch grid; -o writes int32 [ph, pw, n_soft, height, width] + the resized RGB8 pixels\n"
     "(tools/check_preprocess.py compares them with tools/reference.py)."},
    {"vision-features", "Development", "run the vision tower on one image (no text model)",
     "metal-g4 vision-features --vision FILE --image IMAGE [--image-tokens 280] [-o OUT.bin] [--runs N]\n\n"
     "Prints timing and the soft tokens' size; -o writes int32 [n_soft, hidden] + float32 soft tokens\n"
     "(tools/check_vision.py compares them with tools/reference.py)."},
    {"chat-template", "Development", "render an OpenAI messages array with Gemma 4's template",
     "metal-g4 chat-template --messages MSGS.json [--think]"},
    {"engine", nullptr, "options shared by run, serve, bench and logits",
     "  --ctx N                    context length (32768)\n"
     "  --kv q8|f16                KV-cache format (q8)\n"
     "  --chunk N                  prefill chunk, multiple of 128 (512)\n"
     "  --cache-size SIZE          SSD budget for saved chats, e.g. 16G (16G; 0 = off)\n"
     "  --cache-dir DIR            where saved chats go (cache/kv)\n"
     "  --cache-min N              don't save chats shorter than N tokens (1024)\n"
     "  --no-checkpoint            drop the sliding-window checkpoint (saves 0.67 GB)\n"
     "  --vision [FILE]            image input: load the vision tower (models/<model or repo>.g4v,\n"
     "                             or FILE); ~0.7 GB weights + scratch for the --image-tokens budget\n"
     "  --image-tokens N           largest image budget, 70|140|280|560|1120 soft tokens (280)\n"
     "  --drafter NAME|REPO|DIR    speculative decoding with a Gemma 4 31B assistant (MTP) drafter: a\n"
     "                             .g4d in models/ (convert-drafter), an HF repo or a checkpoint dir\n"
     "                             (model_type gemma4_assistant) (run, serve); same\n"
     "                             output distribution, ~1.3x faster sampled / ~1.6x greedy; +0.3 GB\n"
     "  --spec-nodes N             draft tokens per step, 1..15 (15)\n"
     "  --no-spec                  turn speculative decoding off (over a --drafter in defaults.conf)\n"
     "  --verbose                  print every GPU allocation at start\n\n"
     "MODEL is a path or a name in models/ (with or without .g4m)."},
};

void help_overview() {
  FILE* f = stdout;
  term::logo(f);
  printf("  %s  metal-g4 <command> [options]      %s\n\n", term::bold(f, "usage").c_str(),
         term::dim(f, "metal-g4 help <command> for details").c_str());
  const char* last = "";
  for (const CmdHelp& c : kCmds) {
    if (!c.group) continue;
    if (strcmp(c.group, last) != 0) {
      printf("  %s\n", term::accent(f, c.group).c_str());
      last = c.group;
    }
    printf("    %-14s %s\n", c.name, term::dim(f, c.summary).c_str());
  }
  printf("\n  %s\n", term::accent(f, "Examples").c_str());
  printf("    metal-g4 convert google/gemma-4-31B-it --quant q4k\n");
  printf("    metal-g4 serve -m gemma-4-31B-it-q4k --min-p 0.05\n");
  printf("    metal-g4 run -m gemma-4-31B-it-q4k -i\n\n");
}

int help_command(const std::string& name) {
  for (const CmdHelp& c : kCmds)
    if (name == c.name) {
      printf("\n  %s  %s\n\n", term::bold(stdout, c.name).c_str(), term::dim(stdout, c.summary).c_str());
      std::stringstream ss(c.details);
      for (std::string line; std::getline(ss, line);) printf(line.empty() ? "\n" : "  %s\n", line.c_str());
      printf("\n");
      return 0;
    }
  fprintf(stderr, "%s no command '%s' (metal-g4 help)\n", term::bad(stderr, "error:").c_str(), name.c_str());
  return 1;
}


int unknown_command(const std::string& cmd) {
  std::string best;
  int bd = 3;
  for (const CmdHelp& c : kCmds) {
    if (!c.group) continue;
    const int dd = edit_distance(cmd, c.name);
    if (dd < bd || (std::string(c.name).rfind(cmd, 0) == 0 && cmd.size() >= 2)) bd = std::min(dd, bd), best = c.name;
  }
  fprintf(stderr, "%s unknown command '%s'.%s See metal-g4 help.\n", term::bad(stderr, "error:").c_str(), cmd.c_str(),
          best.empty() ? "" : strf(" Did you mean %s?", term::bold(stderr, best).c_str()).c_str());
  return 1;
}

// Startup block shared by serve and run -i: what is loaded, where memory went, cache state.
// Why a plain --vision picked the tower it did when it is not the model's own (startup summary).
std::string g_vision_note;
std::string g_spec_note;  // drafter line of the startup summary (spec_opts)

void startup_summary(Engine& eng, const PromptCache& cache, const std::string& name) {
  FILE* f = stderr;
  term::logo(f);
  const Engine::LoadInfo li = eng.load_info();
  std::string fmt;
  try {
    Json p = Json::parse(li.provenance);
    fmt = p.str_or("format", strf("q%d", (int)p.num_or("bits", 0)));
    if (p.str_or("imatrix", "none") != "none") fmt += " + imatrix";
  } catch (const std::exception&) {
  }
  term::kv(f, "model", term::bold(f, name) + term::dim(f, strf("  %s · %s · loaded in %.1f s", fmt.c_str(),
                                                               term::bytes((double)li.weight_bytes).c_str(), li.seconds)));
  term::kv(f, "memory", strf("%s of %s GPU budget", term::bytes((double)li.gpu_bytes).c_str(),
                             term::bytes((double)li.gpu_budget).c_str()) +
                            term::dim(f, "  (all allocated now; --verbose lists it)"));
  term::kv(f, "context", strf("%d tokens", eng.max_ctx()));
  if (const VisionTower* v = eng.vision())
    term::kv(f, "vision", std::filesystem::path(v->path()).filename().string() +
                              term::dim(f, strf("  up to %d tokens per image · %s", v->max_tokens(),
                                                term::bytes((double)(v->weight_bytes() + v->scratch_bytes())).c_str())));
  if (eng.vision() && !g_vision_note.empty()) term::kv(f, "", term::dim(f, g_vision_note));
  if (eng.has_drafter()) term::kv(f, "drafter", g_spec_note);
  if (cache.disk_enabled())
    term::kv(f, "cache", strf("%d saved chat%s · %s of %s on SSD", cache.saved_states(),
                              cache.saved_states() == 1 ? "" : "s", term::bytes((double)cache.disk_used()).c_str(),
                              term::bytes((double)cache.max_bytes()).c_str()));
  else
    term::kv(f, "cache", term::dim(f, "SSD cache off"));
}

std::string sampler_summary(const SamplerOptions& o) {
  std::string s = strf("temp %.1f · top-p %.2g · top-k %d", o.temperature, o.top_p, o.top_k);
  if (o.min_p > 0) s += strf(" · min-p %.2g", o.min_p);
  if (o.repetition_penalty != 1) s += strf(" · rep-pen %.2g", o.repetition_penalty);
  if (o.dry_multiplier > 0) s += strf(" · dry %.2g", o.dry_multiplier);
  if (o.xtc_probability > 0) s += strf(" · xtc %.2g", o.xtc_probability);
  return s;
}

// "-m name" -> models/name.g4m when `name` is not an existing file.
std::string model_path(const std::string& m) {
  if (m.empty() || std::ifstream(m).good()) return m;
  for (const std::string& p : {data_path("models/" + m), data_path("models/" + m + ".g4m")})
    if (std::ifstream(p).good()) return p;
  die("model '%s' not found (as a path or in %s)", m.c_str(), data_path("models").c_str());
}

// Sampler flags shared by run and serve (for serve: defaults for parameters a request omits).
SamplerOptions sampler_opts(const Args& a) {
  SamplerOptions so;
  so.temperature = a.getf("--temp", 1.0f);
  so.top_k = a.geti("--top-k", 64);
  so.top_p = a.getf("--top-p", 0.95f);
  so.min_p = a.getf("--min-p", 0.0f);
  so.repetition_penalty = a.getf("--rep-pen", 1.0f);
  so.dry_multiplier = a.getf("--dry", 0.0f);
  so.dry_base = a.getf("--dry-base", 1.75f);
  so.dry_allowed_length = a.geti("--dry-allowed", 2);
  so.dry_penalty_last_n = a.geti("--dry-last-n", -1);
  so.xtc_probability = a.getf("--xtc", 0.0f);
  so.xtc_threshold = a.getf("--xtc-threshold", 0.1f);
  so.seed = a.geti("--seed", -1);
  return so;
}

// --vision value: a .g4v path or a name in models/ (with or without .g4v).
std::string vision_file(const std::string& v) {
  if (std::ifstream(v).good()) return v;
  for (const std::string& p : {data_path("models/" + v), data_path("models/" + v + ".g4v")})
    if (std::ifstream(p).good()) return p;
  die("vision tower '%s' not found (as a path or in %s)", v.c_str(), data_path("models").c_str());
}

// --image A[,B...]: decode + preprocess each image (budget --image-tokens) and register it with the
// engine. Returns each image's token run (BOI, soft tokens, EOI).
// Decode + preprocess an image file (budget --image-tokens) and register it with the engine.
// Returns its token run (BOI, soft tokens, EOI); throws std::runtime_error with the reason.
std::vector<int> attach_image(Engine& eng, const std::string& path, int budget, bool quiet) {
  if (!eng.vision()) throw std::runtime_error("images need the vision tower: start with --vision");
  RgbImage img;
  ImagePatches p;
  try {
    img = load_image(path);
    p = preprocess_image(img, eng.vision()->config(), budget);
  } catch (const std::exception& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
  if (!quiet)
    log_info("image %s: %dx%d -> %dx%d, %d soft tokens", path.c_str(), img.w, img.h, p.resized.w, p.resized.h,
             p.n_soft);
  return eng.add_image(p);
}

// --image A[,B...]: every image's token run, in order.
std::vector<std::vector<int>> image_runs(Engine& eng, const Args& a) {
  std::vector<std::vector<int>> runs;
  if (!a.flag("--image")) return runs;
  std::stringstream ss(a.get("--image"));
  for (std::string path; std::getline(ss, path, ',');) {
    try {
      runs.push_back(attach_image(eng, path, a.geti("--image-tokens", 280), a.flag("--quiet")));
    } catch (const std::exception& e) {
      die("%s", e.what());
    }
  }
  return runs;
}

// A path as typed or dropped into a terminal: surrounding quotes removed, backslash escapes
// ("my\ photo.jpg") undone, a leading ~ expanded.
std::string typed_path(std::string s) {
  s = trim(s);
  if (s.size() >= 2 && (s[0] == '\'' || s[0] == '"') && s.back() == s[0]) return s.substr(1, s.size() - 2);
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size()) ++i;
    out += s[i];
  }
  if (out.rfind("~/", 0) == 0 && getenv("HOME")) out = std::string(getenv("HOME")) + out.substr(1);
  return out;
}

// Replace each image placeholder (258880, one per image as the chat template emits it) with the
// next image's run.
std::vector<int> expand_images(const std::vector<int>& ids, const std::vector<std::vector<int>>& runs,
                               int image_token) {
  std::vector<int> out;
  size_t k = 0;
  for (int t : ids) {
    if (t != image_token) {
      out.push_back(t);
      continue;
    }
    G4_CHECK(k < runs.size(), "more image placeholders than --image files");
    out.insert(out.end(), runs[k].begin(), runs[k].end());
    ++k;
  }
  G4_CHECK(k == runs.size(), "%zu --image files for %zu image placeholders", runs.size(), k);
  return out;
}

EngineOptions engine_opts(const Args& a) {
  EngineOptions o;
  o.model_path = model_path(a.get("-m"));
  if (o.model_path.empty()) die("no model given: add -m <model> (metal-g4 models lists the converted ones)");
  o.max_ctx = a.geti("--ctx", 32768);
  o.prefill_chunk = a.geti("--chunk", 512);
  std::string kv = a.get("--kv", "q8");
  G4_CHECK(kv == "q8" || kv == "f16", "--kv must be q8 or f16");
  o.kv = kv == "q8" ? KvType::Q8 : KvType::F16;
  o.verbose = !a.flag("--quiet");
  o.memory_detail = a.flag("--verbose");
  o.rewind_checkpoint = !a.flag("--no-checkpoint");
  if (a.flag("--vision")) {
    const std::string v = a.get("--vision");
    if (v == "1") {
      o.vision_path = find_vision_file(o.model_path, G4mHeader::read(o.model_path), &g_vision_note);
      if (o.vision_path.empty())
        die("no vision tower for %s: run metal-g4 convert-vision google/gemma-4-31B-it (finetunes use Google's "
            "tower) or pass --vision FILE",
            std::filesystem::path(o.model_path).stem().c_str());
    } else {
      o.vision_path = vision_file(v);
    }
  }
  o.image_tokens = a.geti("--image-tokens", 280);
  G4_CHECK(valid_soft_tokens(o.image_tokens), "--image-tokens must be 70, 140, 280, 560 or 1120");
  return o;
}

// Speculative decoding: --drafter REPO|DIR loads a Gemma 4 assistant drafter; --no-spec turns it off
// again (e.g. over a defaults.conf entry). Returns the draft nodes per step (0 = off).
// --drafter value: a .g4d file or checkpoint folder, a name in models/ (with or without .g4d), or an
// HF repo id — its converted models/<repo>.g4d if there, else the download (quantised at startup).
std::string drafter_source(const std::string& v) {
  namespace fs = std::filesystem;
  if (fs::exists(v)) return v;
  for (const std::string& p : {data_path("models/" + v), data_path("models/" + v + ".g4d")})
    if (fs::exists(p)) return p;
  if (const std::string p = default_drafter_path(v); fs::is_regular_file(p)) {
    try {
      if (read_g4d(p).provenance.str_or("source", "") == v) return p;
    } catch (const std::exception&) {
    }
  }
  G4_CHECK(std::count(v.begin(), v.end(), '/') == 1, "drafter '%s' not found (as a path, in %s, or as org/repo)",
           v.c_str(), data_path("models").c_str());
  return hf_resolve(v);
}

int spec_opts(const Args& a, EngineOptions* o) {
  if (!a.flag("--drafter") || a.flag("--no-spec")) return 0;
  o->drafter_path = drafter_source(a.get("--drafter"));
  const int n = a.geti("--spec-nodes", 15);
  G4_CHECK(n >= 1 && n <= 15, "--spec-nodes must be 1..15");
  g_spec_note = std::filesystem::path(o->drafter_path).filename().string() +
                (std::filesystem::is_directory(o->drafter_path) ? term::dim(stderr, " (quantised at startup: convert-drafter saves that)") : "") +
                term::dim(stderr, strf("  speculative decoding · %d draft tokens per step (--no-spec: off)", n));
  return n;
}

// SSD prompt cache: --cache-size caps the disk used by saved KV states (all models); 0 disables.
PromptCacheOptions cache_opts(const Args& a, const char* default_size) {
  PromptCacheOptions o;
  o.max_bytes = parse_size(a.get("--cache-size", default_size));
  o.dir = a.get("--cache-dir");
  o.min_tokens = a.geti("--cache-min", 1024);
  o.verbose = !a.flag("--quiet");
  o.announce = false;  // run / serve show it in their startup summary
  return o;
}

volatile sig_atomic_t g_interrupted = 0;
void on_sigint(int) { g_interrupted = 1; }
// Ctrl-C stops generation / input instead of killing the process, so the prompt cache gets saved.
void install_sigint() {
  struct sigaction sa {};
  sa.sa_handler = on_sigint;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;  // no SA_RESTART: a blocked read returns and the input loop ends
  sigaction(SIGINT, &sa, nullptr);
}

// Gemma 4 chat format: <bos><|turn>user\n...<turn|>\n<|turn>model\n
std::string chat_turn(const std::string& user, bool first, bool think) {
  std::string s;
  if (first && think) s += "<|turn>system\n<|think|><turn|>\n";
  s += "<|turn>user\n" + user + "<turn|>\n<|turn>model\n";
  return s;
}

bool is_eos(const ModelConfig& c, int id) {
  for (int e : c.eos_ids)
    if (e == id) return true;
  return false;
}

// Generate until EOS / limit, streaming to stdout. The thinking channel (<|channel> ... <channel|>)
// goes to stderr dimmed when show_thoughts, else is hidden. Returns generated token count.
int generate(Engine& eng, Decoder& dec, const float* logits, int max_new, bool show_thoughts, double* t_decode) {
  const Tokenizer& tok = eng.tokenizer();
  const int ch_open = tok.token_id("<|channel>"), ch_close = tok.token_id("<channel|>");
  bool in_channel = false, eos = false;
  int n = 0;
  double t0 = now_s();
  dec.begin(logits);
  while (n < max_new && dec.ctx_len() < eng.max_ctx() && !g_interrupted) {
    const int id = dec.next();
    if ((eos = is_eos(eng.config(), id))) break;
    if (id == ch_open) {
      in_channel = true;
      if (show_thoughts) fputs("\x1b[2m", stderr);
    } else if (id == ch_close) {
      in_channel = false;
      if (show_thoughts) fputs("\x1b[0m\n", stderr);
    } else if (!tok.is_special(id)) {
      std::string piece = tok.piece(id);
      if (!in_channel) {
        fwrite(piece.data(), 1, piece.size(), stdout);
        fflush(stdout);
      } else if (show_thoughts) {
        fwrite(piece.data(), 1, piece.size(), stderr);
      }
    }
    ++n;
  }
  dec.finish(!eos);  // the cache keeps every shown token (the EOS is not part of it)
  *t_decode = now_s() - t0;
  return n;
}

// " · spec 2.9 tok/step" for the run summary (empty without speculative decoding).
std::string spec_summary(const Decoder& dec) {
  const Decoder::Stats& s = dec.stats();
  if (!dec.speculative() || s.steps == 0) return "";
  return strf(" · spec %.2f tok/step (draft %.1f + verify %.1f ms)", (double)s.spec_tokens / s.steps,
              1e3 * s.draft_s / s.steps, 1e3 * s.verify_s / s.steps);
}

// Model name for display: file name without directory and .g4m.
std::string model_label(const Args& a) {
  std::string name = a.get("-m");
  if (size_t sl = name.rfind('/'); sl != std::string::npos) name = name.substr(sl + 1);
  if (size_t dot = name.rfind(".g4m"); dot != std::string::npos) name = name.substr(0, dot);
  return name;
}

int cmd_run(const Args& a) {
  EngineOptions eo = engine_opts(a);
  const int spec_nodes = spec_opts(a, &eo);
  Engine eng(eo);
  const ModelConfig& c = eng.config();
  Sampler smp = Sampler::from_tokenizer(eng.tokenizer(), c.vocab);
  smp.reset(sampler_opts(a));
  Decoder dec(eng, smp, spec_nodes);
  const int max_new = a.geti("-n", 512);
  const bool raw = a.flag("--raw"), think = a.flag("--think");
  PromptCache cache(eng, cache_opts(a, "16G"));
  install_sigint();

  // Like a chat frontend, every turn submits the whole conversation; the prompt cache recomputes
  // only what is new.
  std::vector<int> convo;
  // --image: the first turn's user message starts with the images (as a frontend sends image parts
  // before the text).
  // Images waiting for the next message (--image for the first; /image PATH in -i).
  std::vector<std::vector<int>> images = image_runs(eng, a);
  auto turn = [&](const std::string& text, bool first) {
    std::string user = text;
    // --raw with its own <|image|> placeholders places the images there; otherwise they lead.
    const bool placed = raw && user.find("<|image|>") != std::string::npos;
    if (!placed)
      for (size_t k = 0; k < images.size(); ++k) user = "<|image|>" + user;
    std::string prompt = raw ? user : chat_turn(user, first, think);
    std::vector<int> ids = eng.tokenizer().encode(prompt);
    if (!images.empty()) ids = expand_images(ids, images, eng.vision()->config().image_token);
    images.clear();
    if (first) ids.insert(ids.begin(), c.bos_id);
    convo.insert(convo.end(), ids.begin(), ids.end());
    const size_t prompt_len = convo.size();
    double t0 = now_s();
    PrefillInfo pi;
    const float* logits = cache.prefill(convo, &pi);
    double tp = now_s() - t0, td = 0;
    int n = generate(eng, dec, logits, max_new, think, &td);
    g_interrupted = 0;
    if (!raw) {
      int end = 106;  // <turn|> closes the model turn in the cache
      eng.forward(&end, 1, false);
      std::string nl = "\n";
      std::vector<int> nl_ids = eng.tokenizer().encode(nl);
      eng.forward(nl_ids.data(), (int)nl_ids.size(), false);
    }
    convo = eng.cached_tokens();
      fprintf(stderr, "\n%s\n",
            term::dim(stderr, strf("[prompt %zu tok (%d cached%s), %d computed in %.2fs (%.0f tok/s) | gen %d tok %.2f tok/s%s | ctx %d/%d]",
                                   prompt_len, pi.reused, pi.from_disk ? " from disk" : "", pi.computed, tp,
                                   pi.computed / std::max(tp - pi.t_disk, 1e-9), n, n / std::max(td, 1e-9),
                                   spec_summary(dec).c_str(), eng.pos(), eng.max_ctx())).c_str());
  };

  if (a.flag("-i")) {
    bool first = true;
    std::string line;
    startup_summary(eng, cache, model_label(a));
    term::kv(stderr, "sampler", sampler_summary(smp.options()) + (think ? " · thinking on" : ""));
    fprintf(stderr, "\n  %s\n", term::dim(stderr, eng.vision() ? "empty line, Ctrl-D or Ctrl-C to quit · /image PATH attaches "
                                                                 "a photo to your next message"
                                                               : "empty line, Ctrl-D or Ctrl-C to quit").c_str());
    if (dec.available()) fprintf(stderr, "  %s\n", term::dim(stderr, "/spec toggles speculative decoding").c_str());
    while (!g_interrupted) {
      fprintf(stderr, "\n%s ", term::paint(stderr, "1;38;5;117", "you ›").c_str());
      if (!std::getline(std::cin, line) || line.empty()) break;
      if (line == "/spec") {
        if (!dec.available()) {
          fprintf(stderr, "%s\n", term::dim(stderr, "no drafter loaded (start with --drafter REPO|DIR)").c_str());
        } else {
          dec.set_enabled(!dec.speculative());
          fprintf(stderr, "%s\n", term::dim(stderr, dec.speculative() ? "speculative decoding on" : "speculative decoding off").c_str());
        }
        continue;
      }
      if (line == "/image" || line.rfind("/image ", 0) == 0) {
        const std::string path = typed_path(line.substr(6));
        if (path.empty()) {
          fprintf(stderr, "%s\n", term::dim(stderr, "usage: /image PATH (drag a file into the terminal to paste its path)").c_str());
          continue;
        }
        try {
          images.push_back(attach_image(eng, path, a.geti("--image-tokens", 280), true));
          fprintf(stderr, "%s\n", term::dim(stderr, strf("attached %s (%d tokens) · %zu image%s for your next message",
                                                         std::filesystem::path(path).filename().c_str(),
                                                         (int)images.back().size() - 2, images.size(),
                                                         images.size() == 1 ? "" : "s")).c_str());
        } catch (const std::exception& e) {
          fprintf(stderr, "%s\n", term::paint(stderr, "31", std::string("cannot attach: ") + e.what()).c_str());
        }
        continue;
      }
      turn(line, first);
      first = false;
    }
    cache.save();
    return 0;
  }
  std::string text = a.get("-p");
  if (a.flag("-f")) {
    std::ifstream f(a.get("-f"));
    std::stringstream ss;
    ss << f.rdbuf();
    text = ss.str();
  }
  G4_CHECK(!text.empty(), "provide -p PROMPT, -f FILE or -i");
  turn(text, true);
  printf("\n");
  cache.save();
  return 0;
}

std::atomic<bool> g_stop{false};
void on_stop_signal(int) { g_stop = true; }

int cmd_serve(const Args& a) {
  if (a.flag("--dashboard") && !(isatty(STDIN_FILENO) && isatty(STDOUT_FILENO)))
    die("--dashboard needs an interactive terminal (stdin and stdout)");
  EngineOptions eo = engine_opts(a);
  const int spec_nodes = spec_opts(a, &eo);
  const PromptCacheOptions co = cache_opts(a, "16G");
  auto engp = std::make_unique<Engine>(eo);
  auto cachep = std::make_unique<PromptCache>(*engp, co);
  Engine& eng = *engp;
  PromptCache& cache = *cachep;
  ServerOptions o;
  o.host = a.get("--host", "127.0.0.1");
  o.port = a.geti("--port", 8080);
  o.thinking = a.flag("--think");
  o.idle_save_s = a.getf("--idle-save", 30);
  o.unload_after_s = a.getf("--unload-after", 10) * 60;
  o.sampler = sampler_opts(a);
  o.spec_nodes = spec_nodes;
  o.verbose = !a.flag("--quiet");
  o.model_name = model_label(a);
  o.sampler_desc = sampler_summary(o.sampler) + (o.thinking ? " · thinking on" : "");
  o.dashboard = a.flag("--dashboard");
  if (!o.dashboard) {
  startup_summary(eng, cache, o.model_name);
  term::kv(stderr, "sampler", sampler_summary(o.sampler) + (o.thinking ? " · thinking on" : "") +
                                  term::dim(stderr, "  (defaults; requests override)"));
  term::kv(stderr, "saver", o.unload_after_s > 0
                                ? strf("unload the model after %g min idle", o.unload_after_s / 60) +
                                      term::dim(stderr, "  (--unload-after; the next request reloads it)")
                                : std::string("off") + term::dim(stderr, "  (--unload-after 0)"));
  term::kv(stderr, "serving", term::accent(stderr, strf("http://%s:%d/v1", o.host.c_str(), o.port)) +
                                  term::dim(stderr, "  OpenAI-compatible API"));
  fprintf(stderr, "\n  %s\n\n", term::dim(stderr, "Ctrl-C to stop · requests are logged below").c_str());
  }
  struct sigaction sa {};
  sa.sa_handler = on_stop_signal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  signal(SIGPIPE, SIG_IGN);
  run_server(std::move(engp), std::move(cachep), eo, co, o, g_stop);
  return 0;
}

int cmd_bench(const Args& a) {
  Engine eng(engine_opts(a));
  const int np = a.geti("--prompt", 512), ng = a.geti("--gen", 128);
  std::vector<int> ids(np);
  for (int i = 0; i < np; ++i) ids[i] = 1000 + (i * 7919) % 200000;  // arbitrary non-special ids
  ids[0] = eng.config().bos_id;
  double t0 = now_s();
  eng.forward(ids.data(), np, true);
  double tp = now_s() - t0;
  int tok = 1000;
  double gpu = 0;
  t0 = now_s();
  for (int i = 0; i < ng; ++i) {
    eng.forward(&tok, 1, true);
    gpu += eng.last_gpu_time();
  }
  double tg = now_s() - t0;
  if (a.flag("--verify")) {  // cost of a T-token forward (speculative verification) vs one token, GPU time
    const int maxT = std::min(16, a.geti("--verify", 16));
    std::vector<double> best(maxT + 1, 1e9);
    std::vector<int> t(16, 1000);
    const int base = eng.pos();
    for (int round = 0; round < 5; ++round)
      for (int T = 1; T <= maxT; ++T) {
        eng.forward(t.data(), T, true);
        best[T] = std::min(best[T], eng.last_gpu_time());
        eng.rewind(base);
      }
    printf("verify at depth %d (GPU ms, ratio to 1 token):\n", base);
    for (int T = 1; T <= maxT; ++T) printf("  T=%-2d %6.2f ms  %.2fx\n", T, best[T] * 1e3, best[T] / best[1]);
    return 0;
  }
  printf("prefill %d tok: %.2fs  %.1f tok/s\n", np, tp, np / tp);
  printf("decode  %d tok: %.2fs  %.2f tok/s  (%.2f ms/tok wall, %.2f ms/tok GPU)\n", ng, tg, ng / tg,
         1000 * tg / ng, 1000 * gpu / ng);
  return 0;
}

// ---- mtp-eval: how many tokens would a Gemma 4 assistant (MTP) drafter get accepted? ----------
// Generates with the target as usual; K steps later, runs the drafter chain (CPU, fp32) from each
// position teacher-forced on the tokens the target actually produced, and compares its
// distributions with the target's (both after the same sampler transforms, XTC excluded).

using SparseDist = std::vector<std::pair<int, float>>;  // (token, prob), sorted by token

// The distribution Sampler::sample draws from (top-k -> top-p -> min-p on adjusted logits).
SparseDist sampler_dist(const float* l, int V, const SamplerOptions& o) {
  int am = 0;
  for (int i = 1; i < V; ++i)
    if (l[i] > l[am]) am = i;
  if (o.temperature <= 0.0f) return {{am, 1.0f}};
  const float T = o.temperature, mx = l[am];
  std::vector<int> idx;
  for (int i = 0; i < V; ++i)
    if (l[i] >= mx - 20.0f * T) idx.push_back(i);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return l[a] > l[b]; });
  if (o.top_k > 0 && (int)idx.size() > o.top_k) idx.resize(o.top_k);
  std::vector<double> p(idx.size());
  double sum = 0;
  for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((l[idx[i]] - mx) / T));
  size_t keep = 0;
  double cum = 0, tot = 0;
  for (size_t i = 0; i < idx.size(); ++i) {
    if (o.min_p > 0.0f && i > 0 && p[i] < o.min_p * p[0]) break;
    tot += p[i];
    keep = i + 1;
    if (o.top_p < 1.0f && (cum += p[i] / sum) >= o.top_p) break;
  }
  SparseDist d;
  for (size_t i = 0; i < keep; ++i) d.push_back({idx[i], (float)(p[i] / tot)});
  std::sort(d.begin(), d.end());
  return d;
}

double overlap(const SparseDist& p, const SparseDist& q) {  // sum_i min(p_i, q_i)
  double s = 0;
  for (size_t i = 0, j = 0; i < p.size() && j < q.size();) {
    if (p[i].first < q[j].first) ++i;
    else if (p[i].first > q[j].first) ++j;
    else s += std::min(p[i++].second, q[j++].second);
  }
  return s;
}

double prob_of(const SparseDist& p, int id) {
  auto it = std::lower_bound(p.begin(), p.end(), std::make_pair(id, -1.0f));
  return it != p.end() && it->first == id ? it->second : 0.0;
}

// ---- spec-check: speculative decoding against the plain paths ---------------------------------
// After a prefill of --ids: the GPU drafter vs the CPU reference drafter (runtime/mtp_cpu), a
// branching draft tree (Engine::verify_tree) vs the same paths as plain chunks, and the cache after
// accept_tree vs a plain decode of the accepted tokens. Use --kv f16 (Q8 KV turns any summation-order
// change into ~1e-3 KL); expect KL <= ~3e-4 and equal top-1 everywhere.
int cmd_spec_check(const Args& a) {
  EngineOptions eo = engine_opts(a);
  const std::string ddir = drafter_source(a.get("--drafter"));
  G4_CHECK(std::filesystem::is_directory(ddir), "spec-check needs the drafter checkpoint folder (the CPU reference reads it)");
  eo.drafter_path = ddir;
  Engine eng(eo);
  const int V = eng.config().vocab, H = eng.config().hidden;
  std::vector<int> ids;
  {
    std::stringstream ss(a.get("--ids"));
    for (int x; ss >> x;) ids.push_back(x);
  }
  G4_CHECK(ids.size() >= 8, "--ids: give a prompt of at least 8 tokens (> 1,100 to wrap the sliding window)");
  auto cmp = [&](const char* what, const float* p, const float* q) {  // KL(softmax p || softmax q)
    double mp = *std::max_element(p, p + V), mq = *std::max_element(q, q + V), sp = 0, sq = 0, k = 0;
    for (int i = 0; i < V; ++i) sp += exp(p[i] - mp), sq += exp(q[i] - mq);
    for (int i = 0; i < V; ++i) {
      const double lp = p[i] - mp - log(sp), lq = q[i] - mq - log(sq);
      k += exp(lp) * (lp - lq);
    }
    const int ap = (int)(std::max_element(p, p + V) - p), aq = (int)(std::max_element(q, q + V) - q);
    printf("  %-34s KL %.2e  top-1 %s\n", what, k, ap == aq ? "same" : "DIFFERENT");
  };
  auto row = [&](const float* l, int r) { return std::vector<float>(l + (size_t)r * V, l + (size_t)(r + 1) * V); };
  const float* l0 = eng.forward(ids.data(), (int)ids.size(), true);
  const int n = eng.pos(), r = (int)(std::max_element(l0, l0 + V) - l0);

  printf("drafter, GPU (q4) vs CPU (fp32), %d keys:\n", n);
  {
    MtpDrafter dr(ddir);
    std::vector<float> emb(H), cl(V), ch(H), cl2(V), ch2(H);
    const Engine::DraftView v = eng.draft_view();
    eng.embed_row(r, emb.data());
    dr.step(emb.data(), v.hidden, v, n, n, cl.data(), ch.data());
    const int src = -1;
    const std::vector<float> g1 = row(eng.draft(&r, &src, 1), 0);
    cmp("depth 1", cl.data(), g1.data());
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(), [&](int x, int y) { return g1[x] > g1[y]; });
    const int t3[3] = {idx[0], idx[1], idx[2]}, s3[3] = {0, 0, 0};
    const float* g2 = eng.draft(t3, s3, 3);
    for (int k = 0; k < 3; ++k) {
      eng.embed_row(t3[k], emb.data());
      dr.step(emb.data(), ch.data(), v, n, n, cl2.data(), ch2.data());
      cmp(strf("depth 2, rank-%d branch", k).c_str(), cl2.data(), g2 + (size_t)k * V);
    }
  }

  // Tree: root r with branches a (3 deep) and b (2 deep); tokens taken from the prompt.
  const int a1 = ids[ids.size() / 2], a2 = ids[ids.size() / 3], a3 = ids[1], b1 = ids[ids.size() / 4], b2 = ids[2];
  const int tt[6] = {r, a1, a2, a3, b1, b2}, par[6] = {-1, 0, 1, 2, 0, 4};
  printf("tree [r [a1 a2 a3] [b1 b2]] vs plain chunks:\n");
  const float* tl = eng.verify_tree(tt, par, 6);
  std::vector<float> L(tl, tl + 6 * (size_t)V);
  eng.rewind(n);  // nothing was committed (no accept_tree)
  const int ca[4] = {r, a1, a2, a3}, cb[3] = {r, b1, b2};
  const float* c = eng.forward_rows(ca, 4);
  for (int k = 0; k < 4; ++k) cmp(strf("node %d (chain a row %d)", k, k).c_str(), c + (size_t)k * V, L.data() + (size_t)k * V);
  eng.rewind(n);
  c = eng.forward_rows(cb, 3);
  cmp("node 4 (chain b row 1)", c + V, L.data() + 4 * (size_t)V);
  cmp("node 5 (chain b row 2)", c + 2 * (size_t)V, L.data() + 5 * (size_t)V);
  eng.rewind(n);

  printf("cache after accepting [r b1 b2], next token:\n");
  const int x = ids[3], path[3] = {0, 4, 5};
  eng.verify_tree(tt, par, 6);
  eng.accept_tree(path, 3);
  const std::vector<float> g = row(eng.forward(&x, 1), 0);
  eng.rewind(n);
  for (int t : cb) eng.forward(&t, 1);
  cmp("vs plain decode of r b1 b2 x", eng.forward(&x, 1), g.data());
  return 0;
}

int cmd_mtp_eval(const Args& a) {
  const int K = a.geti("--k", 4), max_new = a.geti("-n", 256);
  G4_CHECK(K >= 1 && K <= 7, "--k must be 1..7");
  const double d_cost = std::stod(a.get("--draft-cost", "0.03"));
  std::vector<std::string> prompts;
  if (a.flag("-p")) prompts.push_back(a.get("-p"));
  if (a.flag("-f")) {
    std::ifstream in(a.get("-f"));
    G4_CHECK(in.good(), "cannot read %s", a.get("-f").c_str());
    for (std::string line; std::getline(in, line);) {
      if (line.empty()) continue;
      for (size_t i; (i = line.find("\\n")) != std::string::npos;) line.replace(i, 2, "\n");
      prompts.push_back(line);
    }
  }
  G4_CHECK(!prompts.empty(), "give prompts with -p TEXT or -f FILE (one user message per line, \\n = newline)");
  std::string system = a.get("--system", "");
  for (size_t i; (i = system.find("\\n")) != std::string::npos;) system.replace(i, 2, "\n");

  const std::string ddir = hf_resolve(a.get("--drafter", "NeuR0mancR/Scotoma-2-31B-MTP"));
  MtpDrafter dr(ddir);
  Engine eng(engine_opts(a));
  const ModelConfig& c = eng.config();
  G4_CHECK(dr.vocab() == c.vocab && dr.backbone() == c.hidden, "drafter does not match the model (vocab %d, hidden %d)",
           dr.vocab(), dr.backbone());
  Sampler smp = Sampler::from_tokenizer(eng.tokenizer(), c.vocab);
  const SamplerOptions so = sampler_opts(a);
  smp.reset(so);
  const int V = c.vocab, H = c.hidden;

  // Verification cost c(T) = GPU time of a T-token forward relative to T = 1, 512 tokens deep.
  const int maxT = 16;  // verification chunk limit (Engine::forward_rows)
  std::vector<double> cost(maxT + 1, 0.0);
  {
    std::vector<int> ids(512);
    for (int i = 0; i < 512; ++i) ids[i] = 1000 + (i * 7919) % 200000;
    ids[0] = c.bos_id;
    eng.forward(ids.data(), 512, false);
    std::vector<int> t(maxT, 1000);
    for (int T = 1; T <= maxT; ++T) {
      double best = 1e9;
      for (int r = 0; r < 6; ++r) {
        eng.forward(t.data(), T, true);
        if (r > 0) best = std::min(best, eng.last_gpu_time());
        eng.rewind(512);
      }
      cost[T] = best;
    }
    for (int T = maxT; T >= 1; --T) cost[T] /= cost[1];
    eng.rewind(0);
  }

  long n_bases = 0;
  // Tree drafting: per base, the rank of the actual token among the drafter's (adjusted) logits at
  // each depth of the teacher-forced chain, capped at kRanks (= not in any tree). Along the actual
  // path a tree node's children are exactly that chain's candidates, so a tree (a prefix-closed set
  // of rank sequences) accepts the longest prefix of these ranks that is one of its nodes.
  constexpr int kRanks = 8;
  std::vector<std::vector<uint8_t>> ranks;
  std::vector<int> rank_prompt;
  std::vector<long> hist_len(K + 1, 0);           // greedy chain: leading matches (argmax q == token)
  std::vector<double> e_spec(K + 1, 0), e_greedy(K + 1, 0);  // sum over bases of accepted drafts, chain length k
  std::vector<double> a_spec(K + 1, 0), a_greedy(K + 1, 0);  // mean per-depth acceptance
  std::vector<float> emb(H), hid(H), hnext(H), dlog(V);
  double t_draft = 0;
  long n_draft = 0;
  install_sigint();

  for (size_t pi = 0; pi < prompts.size() && !g_interrupted; ++pi) {
    std::string text;
    if (!system.empty()) text += "<|turn>system\n" + system + "<turn|>\n";
    text += "<|turn>user\n" + prompts[pi] + "<turn|>\n<|turn>model\n";
    std::vector<int> all = eng.tokenizer().encode(text);
    all.insert(all.begin(), c.bos_id);
    eng.rewind(0);
    const float* logits = eng.forward(all.data(), (int)all.size(), true);
    const int p0 = (int)all.size();
    std::map<int, std::vector<float>> hs;  // hs[n]: target final-norm output of position n - 1
    std::map<int, SparseDist> pd;           // pd[n]: target distribution for the token at n
    fprintf(stderr, "\n\x1b[2m[%zu/%zu] %d prompt tokens\x1b[0m\n", pi + 1, prompts.size(), p0);
    for (int gen = 0; gen < max_new && eng.pos() < eng.max_ctx() - 1 && !g_interrupted; ++gen) {
      const int n = eng.pos();
      const float* hv = eng.draft_view().hidden;
      hs[n].assign(hv, hv + H);
      pd[n] = sampler_dist(smp.adjusted_logits(logits, all.data(), n), V, so);
      const int id = smp.sample(logits, all.data(), n);
      all.push_back(id);
      if (!eng.tokenizer().is_special(id)) {
        std::string piece = eng.tokenizer().piece(id);
        fwrite(piece.data(), 1, piece.size(), stdout);
        fflush(stdout);
      }
      // Base b = n - K: every token and target distribution of its chain is known now, and the KV
      // cache still holds what the drafter needs (keys < b; the sliding ring keeps the last 1536).
      const int b = n - K;
      if (b >= p0) {
        const Engine::DraftView v = eng.draft_view();
        double t0 = now_s();
        memcpy(hid.data(), hs[b].data(), sizeof(float) * H);
        bool alive = true;
        int len = 0;
        std::vector<uint8_t> rk(K, kRanks);
        double ps = 1, pg = 1;
        for (int j = 1; j <= K; ++j) {
          eng.embed_row(all[b + j - 1], emb.data());
          dr.step(emb.data(), hid.data(), v, b, b, dlog.data(), hnext.data());
          std::swap(hid, hnext);
          const float* adj = smp.adjusted_logits(dlog.data(), all.data(), b + j);
          {
            const float la = adj[all[b + j]];
            int r = 0;
            for (int i = 0; i < V && r < kRanks; ++i) r += adj[i] > la || (adj[i] == la && i < all[b + j]);
            rk[j - 1] = (uint8_t)std::min(r, kRanks);
          }
          const SparseDist q = sampler_dist(adj, V, so);
          int qa = 0;
          for (int i = 1; i < V; ++i)
            if (dlog[i] > dlog[qa]) qa = i;
          if (alive && qa == all[b + j]) ++len;
          else alive = false;
          const double as = overlap(pd[b + j], q), ag = prob_of(pd[b + j], qa);
          a_spec[j] += as, a_greedy[j] += ag;
          ps *= as, pg *= ag;
          for (int k = j; k <= K; ++k) e_spec[k] += ps, e_greedy[k] += pg;
        }
        t_draft += now_s() - t0;
        n_draft += K;
        hist_len[len]++;
        ranks.push_back(rk);
        rank_prompt.push_back((int)pi);
        n_bases++;
        hs.erase(b), pd.erase(b);
      }
      if (is_eos(c, id)) break;
      logits = eng.forward(&id, 1);
    }
    fprintf(stderr, "\n");
  }
  G4_CHECK(n_bases > 0, "nothing measured (replies shorter than --k?)");

  const double nb = (double)n_bases;
  printf("\n\nmtp-eval: %ld positions, k = %d, temp %.2f, top-k %d, top-p %.2f, min-p %.2f, dry %.2f\n", n_bases, K,
         so.temperature, so.top_k, so.top_p, so.min_p, so.dry_multiplier);
  printf("drafter: %s (CPU fp32, %.1f ms per step)\n\n", ddir.c_str(), 1000 * t_draft / std::max(1L, n_draft));
  printf("depth  P(accept) sampled draft  P(accept) greedy draft\n");
  for (int j = 1; j <= K; ++j) printf("  %d          %.3f                  %.3f\n", j, a_spec[j] / nb, a_greedy[j] / nb);
  printf("\ngreedy chain, leading exact matches:");
  for (int l = 0; l <= K; ++l) printf("  %d: %.0f%%", l, 100.0 * hist_len[l] / nb);
  printf("\n\nverify cost c(T) (GPU, vs 1 token):");
  for (int T = 1; T <= K + 1; ++T) printf("  %d: %.2f", T, cost[T]);
  printf("\ndraft step cost assumed %.3f of a target step (--draft-cost)\n\n", d_cost);
  printf("drafts  tokens/step (sampled | greedy draft)  projected speedup (sampled | greedy draft)\n");
  for (int k = 1; k <= K; ++k) {
    const double ts = 1 + e_spec[k] / nb, tg = 1 + e_greedy[k] / nb, step = cost[k + 1] + k * d_cost;
    printf("  %d       %.2f | %.2f                         %.2fx | %.2fx\n", k, ts, tg, ts / step, tg / step);
  }

  // Trees: the best tree with N nodes is the N most frequent rank prefixes (a prefix is at least as
  // frequent as its extensions, so the set is prefix-closed). Fitted on one half of the prompts and
  // scored on the other (2-fold by prompt parity, averaged), so it is not judged on its own data.
  // Verification runs the last accepted token + N nodes (T = N + 1); drafting costs one drafter
  // pass per tree level (batched), --draft-cost each.
  auto key = [&](const std::vector<uint8_t>& r, int len) {
    uint64_t k = 0;
    for (int i = 0; i < len; ++i) k = k * 16 + r[i] + 1;
    return k;
  };
  struct Node { uint64_t k; int depth; double f; };
  auto fit = [&](int fold) {
    std::map<uint64_t, std::pair<int, double>> cnt;  // prefix -> (depth, count)
    for (size_t i = 0; i < ranks.size(); ++i) {
      if ((rank_prompt[i] & 1) != fold) continue;
      for (int d = 1; d <= K && ranks[i][d - 1] < kRanks; ++d) {
        auto& e = cnt[key(ranks[i], d)];
        e.first = d, e.second += 1;
      }
    }
    std::vector<Node> v;
    for (auto& [k, e] : cnt) v.push_back({k, e.first, e.second});
    std::sort(v.begin(), v.end(), [](const Node& a, const Node& b) { return a.f > b.f || (a.f == b.f && a.depth < b.depth); });
    return v;
  };
  auto score = [&](const std::vector<Node>& tree, size_t n_nodes, int fold, int* depth) {
    std::set<uint64_t> in;
    *depth = 0;
    for (size_t i = 0; i < std::min(n_nodes, tree.size()); ++i) in.insert(tree[i].k), *depth = std::max(*depth, tree[i].depth);
    double acc = 0;
    long n = 0;
    for (size_t i = 0; i < ranks.size(); ++i) {
      if ((rank_prompt[i] & 1) == fold) continue;
      int len = 0;
      while (len < K && ranks[i][len] < kRanks && in.count(key(ranks[i], len + 1))) ++len;
      acc += len, ++n;
    }
    return n ? acc / n : 0.0;
  };
  const std::vector<Node> trees[2] = {fit(0), fit(1)};
  const bool two_folds = std::set<int>(rank_prompt.begin(), rank_prompt.end()).size() > 1;
  printf("\ntree drafting (target samples, continue while its token is a child; %s):\n",
         two_folds ? "tree fitted on half the prompts, scored on the other half" : "fitted and scored on the same prompt");
  printf("nodes  depth  tokens/step  verify cost  projected speedup   (chain: k nodes in a line)\n");
  for (int nn : {1, 2, 3, 4, 5, 6, 8, 10, 12, 15}) {
    if (nn + 1 > maxT) break;
    double tok = 0;
    int depth = 0, folds = 0;
    for (int f = 0; f < 2; ++f) {
      if (two_folds || f == 0) {
        int d;
        tok += score(trees[f], nn, two_folds ? f : 1 - f, &d);  // single prompt: score on the fit data
        depth = std::max(depth, d), ++folds;
      }
    }
    tok = 1 + tok / folds;
    const double step = cost[nn + 1] + depth * d_cost;
    const double chain = nn <= K ? 1 + e_greedy[nn] / nb : 0;
    printf("  %-2d    %d      %.2f         %.2fx        %.2fx%s\n", nn, depth, tok, cost[nn + 1], tok / step,
           chain > 0 ? strf("   (chain %.2f -> %.2fx)", chain, chain / (cost[nn + 1] + nn * d_cost)).c_str() : "");
  }
  {  // the shape of the 15-node tree of fold 0, as rank paths
    printf("15-node tree (ranks along each path):");
    for (size_t i = 0; i < std::min<size_t>(15, trees[0].size()); ++i) {
      std::string path;
      for (uint64_t k = trees[0][i].k; k; k /= 16) path = std::to_string(k % 16 - 1) + (path.empty() ? "" : ",") + path;
      printf(" [%s]", path.c_str());
    }
    printf("\n");
  }
  return 0;
}

// Dump logits for validation against tools/reference.py.
//   default : one prefill forward over all ids, logits of the last position  -> [1][vocab]
//   --decode: one token at a time (exercises decode kernels + KV cache)        -> [n][vocab]
int cmd_logits(const Args& a) {
  EngineOptions o = engine_opts(a);
  o.all_logits = a.flag("--all");
  Engine eng(o);
  std::vector<int> ids;
  // --image: in an id list, 258880 stands for the next image (counting within that list) and @N
  // for image N (0-based); each becomes BOI + soft tokens + EOI (@N/: without the EOI). --ids, --warm and --reply share them.
  std::vector<std::vector<int>> runs = image_runs(eng, a);
  auto parse = [&](const std::string& text) {
    std::vector<int> v;
    std::stringstream ss(text);
    size_t next = 0;
    for (std::string w; ss >> w;) {
      int img = -1;
      const bool open_end = w.back() == '/';  // "@N/": without the EOI (cache tests)
      if (w[0] == '@') img = std::stoi(w.substr(1));
      else if (!runs.empty() && std::stoi(w) == eng.vision()->config().image_token) img = (int)next++;
      if (img < 0) {
        v.push_back(std::stoi(w));
        continue;
      }
      G4_CHECK(img < (int)runs.size(), "image %d referenced, %zu --image files given", img, runs.size());
      v.insert(v.end(), runs[img].begin(), runs[img].end() - (open_end ? 1 : 0));
    }
    return v;
  };
  ids = parse(a.get("--ids"));
  G4_CHECK(!ids.empty(), "--ids \"2 105 ...\" required");
  FILE* f = fopen(a.get("-o", "logits.bin").c_str(), "wb");
  G4_CHECK(f, "cannot write output");
  const int V = eng.config().vocab;
  if (a.flag("--warm")) {
    // Prompt-cache check: process --warm first, then --ids through the cache (only the part not
    // shared with --warm is computed). --via-disk saves the warm state, clears the engine and
    // loads it back from disk instead. Output: logits of the last --ids position.
    PromptCacheOptions co = cache_opts(a, a.flag("--via-disk") ? "4G" : "0");
    co.min_tokens = a.geti("--cache-min", 1);
    PromptCache cache(eng, co);
    std::vector<int> warm = parse(a.get("--warm"));
    cache.prefill(warm);
    std::vector<int> reply = parse(a.get("--reply"));  // appended after the warm prompt, like an answer
    if (!reply.empty()) eng.forward(reply.data(), (int)reply.size(), false);
    if (a.flag("--via-disk")) {
      G4_CHECK(cache.save(), "--via-disk: state was not saved (set --cache-dir / --cache-size)");
      eng.reset();
    }
    PrefillInfo pi;
    double t0 = now_s();
    const float* lg = cache.prefill(ids, &pi);
    fprintf(stderr, "reused %d (%s), computed %d in %.3fs\n", pi.reused, pi.from_disk ? "disk" : "memory",
            pi.computed, now_s() - t0);
    fwrite(lg, 4, V, f);
    fclose(f);
    return 0;
  }
  // --from K: process ids[0, K) first (prefill, no output); --decode / --all then cover ids[K, n).
  // Comparing the two at a large K checks the decode and prefill kernels against each other deep
  // in a long context.
  const int from = a.geti("--from", 0);
  G4_CHECK(from >= 0 && from < (int)ids.size(), "--from must be below the number of ids");
  if (from > 0) {
    eng.forward(ids.data(), from, false);
    ids.erase(ids.begin(), ids.begin() + from);
  }
  if (a.flag("--verify")) {  // chunks of N tokens with logits for every row (speculative verification)
    const int nv = a.geti("--verify", 4);
    for (size_t i = 0; i < ids.size(); i += nv) {
      const int T = (int)std::min<size_t>(nv, ids.size() - i);
      fwrite(eng.forward_rows(ids.data() + i, T), 4, (size_t)V * T, f);
    }
  } else if (a.flag("--decode")) {
    for (int id : ids) fwrite(eng.forward(&id, 1), 4, V, f);
  } else if (a.flag("--all")) {
    fwrite(eng.forward_all(ids.data(), (int)ids.size()), 4, (size_t)V * ids.size(), f);
  } else {
    fwrite(eng.forward(ids.data(), (int)ids.size()), 4, V, f);
  }
  fclose(f);
  return 0;
}

// Perplexity of a text file under the model: exp(mean NLL of each next token), BOS-prefixed.
int cmd_ppl(const Args& a) {
  EngineOptions o = engine_opts(a);
  o.all_logits = true;
  o.prefill_chunk = a.geti("--chunk", 128);
  Engine eng(o);
  std::ifstream f(a.get("-f"));
  G4_CHECK(f, "-f FILE required");
  std::stringstream ss;
  ss << f.rdbuf();
  // Instruction-tuned checkpoints model raw text poorly outside their chat format, so by default
  // the text is placed in a model turn and only the text tokens are scored (--raw: bare text).
  std::vector<int> ids = {eng.config().bos_id};
  if (!a.flag("--raw")) {
    std::vector<int> pre = eng.tokenizer().encode("<|turn>user\nContinue the text.<turn|>\n<|turn>model\n");
    ids.insert(ids.end(), pre.begin(), pre.end());
  }
  const size_t score_from = ids.size() - 1;  // first scored prediction: logits at this position
  std::vector<int> body = eng.tokenizer().encode(ss.str(), false);
  ids.insert(ids.end(), body.begin(), body.end());
  const int max_tok = std::min<int>(a.geti("--max-tokens", 1 << 30), eng.max_ctx());
  if ((int)ids.size() > max_tok) ids.resize(max_tok);
  const int V = eng.config().vocab, C = eng.chunk();
  double nll = 0;
  int n = 0;
  double t0 = now_s();
  for (size_t i = 0; i + 1 < ids.size(); i += C) {
    const int T = (int)std::min<size_t>(C, ids.size() - 1 - i);
    const float* lg = eng.forward_all(ids.data() + i, T);
    for (int t = 0; t < T; ++t) {
      if (i + t < score_from) continue;
      const float* r = lg + (size_t)t * V;
      float mx = r[0];
      for (int v = 1; v < V; ++v) mx = std::max(mx, r[v]);
      double z = 0;
      for (int v = 0; v < V; ++v) z += std::exp((double)(r[v] - mx));
      nll += -(r[ids[i + t + 1]] - mx - std::log(z));
      ++n;
    }
  }
  printf("tokens %d  nll %.4f  ppl %.3f  (%.1fs)\n", n, nll / n, std::exp(nll / n), now_s() - t0);
  return 0;
}

// Calibration for activation-aware quantization: run text through the model and record the mean
// square of every quantized matmul's input channels (model/imatrix.h).
//   metal-g4 calib -m model.g4m -f a.txt[,b.txt...] -o stats.g4im [--window 4096]
// Each file is tokenized with special tokens recognised (so chat-formatted text works) and split
// into documents at literal <bos> tokens; each document is processed in independent windows of
// --window tokens, each with <bos> prepended.
int cmd_calib(const Args& a) {
  EngineOptions o = engine_opts(a);
  o.act_stats = true;
  o.rewind_checkpoint = false;
  const int window = a.geti("--window", 4096);
  o.max_ctx = std::max(o.max_ctx >= window ? window : o.max_ctx, 1024);
  Engine eng(o);
  const ModelConfig& c = eng.config();
  std::stringstream fl(a.get("-f"));
  uint64_t total = 0;
  double t0 = now_s();
  for (std::string path; std::getline(fl, path, ',');) {
    std::ifstream f(path);
    G4_CHECK(f, "cannot read %s", path.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    // A literal <bos> separates documents (e.g. conversations): each starts a fresh window.
    std::vector<std::vector<int>> docs(1);
    for (int id : eng.tokenizer().encode(ss.str()))
      if (id != c.bos_id) docs.back().push_back(id);
      else if (!docs.back().empty()) docs.emplace_back();
    for (const std::vector<int>& ids : docs)
      for (size_t i = 0; i < ids.size(); i += window - 1) {
        std::vector<int> w = {c.bos_id};
        w.insert(w.end(), ids.begin() + i, ids.begin() + std::min(ids.size(), i + window - 1));
        eng.reset();
        eng.forward(w.data(), (int)w.size(), false);
        total += w.size();
        fprintf(stderr, "\r  %s: %llu tokens  %.0fs   ", path.c_str(), (unsigned long long)total, now_s() - t0);
      }
  }
  fprintf(stderr, "\n");
  G4_CHECK(total > 0, "-f FILE[,FILE...] with calibration text required");
  ActStats st;
  st.n_layers = c.n_layers;
  st.hidden = c.hidden;
  st.ffn = c.ffn;
  st.tokens = total;
  for (int l = 0; l < c.n_layers; ++l) st.q_dim.push_back(c.q_dim(l));
  st.data = eng.act_stats();
  for (float& v : st.data) v /= (float)total;
  st.save(a.get("-o", "calib.g4im"));
  log_info("wrote %s (%llu tokens)", a.get("-o", "calib.g4im").c_str(), (unsigned long long)total);
  return 0;
}

// Debug: print the Gemma 4 chat rendering of an OpenAI `messages` JSON file (tools/check_chat_template.py).
int cmd_chat_template(const Args& a) {
  std::ifstream f(a.get("--messages"));
  G4_CHECK(f, "--messages FILE.json required");
  std::stringstream ss;
  ss << f.rdbuf();
  ChatRender r = render_gemma4_chat(chat_messages_from_json(Json::parse(ss.str())), a.flag("--think"));
  fwrite(r.text.data(), 1, r.text.size(), stdout);
  return 0;
}

uint64_t dir_bytes(const std::filesystem::path& p) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(p, ec)) return std::filesystem::file_size(p, ec);
  uint64_t n = 0;
  for (auto it = std::filesystem::recursive_directory_iterator(p, ec); !ec && it != std::filesystem::recursive_directory_iterator();
       it.increment(ec))
    if (it->is_regular_file(ec)) n += it->file_size(ec);
  return n;
}

// Saved prompt-cache folders of a model (one per KV format).
std::vector<std::filesystem::path> kv_dirs(const std::string& model, const G4mHeader& h,
                                           const std::string& root = data_path("cache/kv")) {
  std::vector<std::filesystem::path> v;
  for (uint32_t kvt : {(uint32_t)KvType::Q8, (uint32_t)KvType::F16}) {
    std::filesystem::path d =
        std::filesystem::path(root) / strf("%016llx", (unsigned long long)g4m_model_key(model, h.data_len, kvt));
    if (std::filesystem::exists(d)) v.push_back(d);
  }
  return v;
}

// metal-g4 models: converted models (with provenance and saved chats), HF downloads, other cache use.
int cmd_models(const Args& a) {
  namespace fs = std::filesystem;
  std::error_code ec;
  FILE* out = stdout;
  printf("%s %s\n", term::accent(out, "models/").c_str(), term::dim(out, "converted").c_str());
  std::vector<fs::path> files;
  for (auto& e : fs::directory_iterator(data_path("models"), ec))
    if (e.path().extension() == ".g4m") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  if (files.empty()) printf("  (none)\n");
  for (auto& f : files) {
    std::string info;
    uint64_t kv = 0;
    try {
      G4mHeader h = G4mHeader::read(f.string());
      const Json& p = h.provenance;
      info = p.str_or("source", "?") + "  " + p.str_or("format", strf("q%d", (int)p.num_or("bits", 0)));
      if (p.str_or("imatrix", "none") != "none") info += " + imatrix";
      for (auto& d : kv_dirs(f.string(), h)) kv += dir_bytes(d);
    } catch (const std::exception& e) {
      info = std::string("unreadable: ") + e.what();
    }
    std::string nm = f.stem().string();
    if (nm.size() < 36) nm.append(36 - nm.size(), ' ');
    printf("  %s %8s  %s%s\n", term::bold(out, nm).c_str(), term::bytes((double)dir_bytes(f)).c_str(), info.c_str(),
           kv ? term::dim(out, strf("  (saved chats %s)", term::bytes((double)kv).c_str())).c_str() : "");
  }
  std::vector<fs::path> vis;
  for (auto& e : fs::directory_iterator(data_path("models"), ec))
    if (e.path().extension() == ".g4v") vis.push_back(e.path());
  std::sort(vis.begin(), vis.end());
  if (!vis.empty()) printf("%s %s\n", term::accent(out, "models/").c_str(), term::dim(out, "vision towers (--vision)").c_str());
  for (auto& f : vis) {
    std::string info;
    try {
      G4vHeader h = G4vHeader::read(f.string());
      info = h.provenance.str_or("source", "?") + "  " + h.provenance.str_or("format", "?");
    } catch (const std::exception& e) {
      info = std::string("unreadable: ") + e.what();
    }
    std::string nm = f.filename().string();
    if (nm.size() < 36) nm.append(36 - nm.size(), ' ');
    printf("  %s %8s  %s\n", term::bold(out, nm).c_str(), term::bytes((double)dir_bytes(f)).c_str(), info.c_str());
  }
  std::vector<fs::path> drafters;
  for (auto& e : fs::directory_iterator(data_path("models"), ec))
    if (e.path().extension() == ".g4d") drafters.push_back(e.path());
  std::sort(drafters.begin(), drafters.end());
  if (!drafters.empty())
    printf("%s %s\n", term::accent(out, "models/").c_str(), term::dim(out, "drafters (--drafter, speculative decoding)").c_str());
  for (auto& f : drafters) {
    std::string info;
    try {
      const G4dFile g = read_g4d(f.string());
      info = g.provenance.str_or("source", "?") + "  " + g.provenance.str_or("format", "?");
    } catch (const std::exception& e) {
      info = std::string("unreadable: ") + e.what();
    }
    std::string nm = f.filename().string();
    if (nm.size() < 36) nm.append(36 - nm.size(), ' ');
    printf("  %s %8s  %s\n", term::bold(out, nm).c_str(), term::bytes((double)dir_bytes(f)).c_str(), info.c_str());
  }
  printf("%s %s\n", term::accent(out, "cache/hf/").c_str(),
         term::dim(out, "Hugging Face downloads, only needed to convert again").c_str());
  bool any = false;
  for (auto& org : fs::directory_iterator(data_path("cache/hf"), ec))
    for (auto& repo : fs::directory_iterator(org.path(), ec)) {
      if (!repo.is_directory()) continue;
      std::string nm = org.path().filename().string() + "/" + repo.path().filename().string();
      if (nm.size() < 36) nm.append(36 - nm.size(), ' ');
      printf("  %s %8s\n", nm.c_str(), term::bytes((double)dir_bytes(repo.path())).c_str());
      any = true;
    }
  if (!any) printf("  (none)\n");
  printf("%s %s %s\n", term::accent(out, "cache/kv/").c_str(), term::dim(out, "saved chats, all models:").c_str(),
         term::bytes((double)dir_bytes(data_path("cache/kv"))).c_str());
  (void)a;
  return 0;
}

// metal-g4 rm <model name | org/repo> [--yes]: delete a converted model and its saved chats, or a
// Hugging Face download. rm --cache [model]: only the saved chats (of one model or all).
int cmd_rm(const Args& a) {
  namespace fs = std::filesystem;
  std::vector<fs::path> targets;
  std::string what;
  if (a.flag("--cache")) {  // saved chats only: <cache dir>/<16 hex digit model key>/
    G4_CHECK(a.pos.size() <= 1, "usage: metal-g4 rm --cache [model name] [--cache-dir DIR] [--yes]");
    const std::string root = a.get("--cache-dir", data_path("cache/kv"));
    if (a.pos.empty()) {
      std::error_code ec;
      for (auto& e : fs::directory_iterator(root, ec)) {
        const std::string n = e.path().filename().string();
        if (e.is_directory() && n.size() == 16 && n.find_first_not_of("0123456789abcdef") == std::string::npos)
          targets.push_back(e.path());
      }
      std::sort(targets.begin(), targets.end());
      what = "saved chats of all models";
    } else {
      const std::string path = model_path(a.pos[0]);
      targets = kv_dirs(path, G4mHeader::read(path), root);
      what = "saved chats of " + fs::path(path).stem().string();
    }
    if (targets.empty()) {
      printf("no saved chats in %s\n", root.c_str());
      return 0;
    }
  } else {
    G4_CHECK(a.pos.size() == 1, "usage: metal-g4 rm <model name | org/repo> [--yes]   (see metal-g4 models)");
    const std::string name = a.pos[0];
    if (name.find('/') != std::string::npos && !fs::exists(name)) {  // HF download
      fs::path d = fs::path(data_path("cache/hf")) / name;
      G4_CHECK(fs::is_directory(d), "no download %s in %s", name.c_str(), data_path("cache/hf").c_str());
      targets.push_back(d);
      what = "Hugging Face download " + name;
    } else {
      const std::string path = model_path(name);
      const std::string ext = fs::path(path).extension().string();
      G4_CHECK(ext == ".g4m" || ext == ".g4v" || ext == ".g4d", "%s is not a .g4m model, .g4v vision tower or .g4d drafter",
               path.c_str());
      targets.push_back(path);
      if (ext == ".g4v" || ext == ".g4d") {
        what = (ext == ".g4v" ? "vision tower " : "drafter ") + fs::path(path).filename().string();
      } else {
        what = "model " + fs::path(path).stem().string();
        try {
          for (auto& d : kv_dirs(path, G4mHeader::read(path))) targets.push_back(d);
        } catch (const std::exception&) {
        }
      }
    }
  }
  uint64_t total = 0;
  for (auto& t : targets) {
    const uint64_t b = dir_bytes(t);
    total += b;
    printf("  %s  (%.2f GB)\n", t.c_str(), b / kGiB);
  }
  if (!a.flag("--yes")) {
    printf("Delete %s (%.2f GB)? [y/N] ", what.c_str(), total / kGiB);
    fflush(stdout);
    std::string ans;
    if (!std::getline(std::cin, ans) || (ans != "y" && ans != "Y" && ans != "yes")) {
      printf("kept\n");
      return 1;
    }
  }
  for (auto& t : targets) {
    std::error_code ec;
    fs::remove_all(t, ec);
    G4_CHECK(!ec, "cannot delete %s: %s", t.c_str(), ec.message().c_str());
  }
  printf("deleted %s (%.2f GB freed)\n", what.c_str(), total / kGiB);
  return 0;
}

int cmd_info_vision(const std::string& path) {
  G4vHeader h = G4vHeader::read(path);  // validates the tensor table against the config
  const VisionConfig& c = h.cfg;
  printf("provenance: %s\n", h.provenance.dump().c_str());
  printf("vision tower: %d layers, hidden %d, %d heads x %d, MLP %d (padded %d), patch %d, pool %d\n", c.n_layers,
         c.hidden, c.n_heads, c.head_dim, c.ffn, c.ffn_pad, c.patch, c.pool);
  printf("image tokens: <|image|> -> %d + N x %d + %d, default %d soft tokens per image\n", c.boi_token,
         c.image_token, c.eoi_token, c.default_soft_tokens);
  double params = 0;
  for (auto& [n, t] : h.tensors)
    if (t.quantized) params += (double)t.rows * t.cols;
  printf("data: %.2f GB, %zu tensors, %.3fB quantized params (incl. padding)\n", h.data_len / kGiB, h.tensors.size(),
         params / 1e9);
  return 0;
}

int cmd_info(const Args& a) {
  G4_CHECK(!a.pos.empty(), "usage: metal-g4 info model.g4m | vision.g4v | drafter.g4d");
  const std::string path = model_path(a.pos[0]);
  if (std::filesystem::path(path).extension() == ".g4v") return cmd_info_vision(path);
  if (std::filesystem::path(path).extension() == ".g4d") {
    const G4dFile g = read_g4d(path);
    const DrafterConfig c = drafter_config(g.config);
    printf("provenance: %s\n", g.provenance.dump().c_str());
    printf("drafter: Gemma 4 assistant, %d layers (hidden %d, ffn %d, %d heads), for hidden %d / vocab %d\n", c.n_layers,
           c.D, c.F, c.n_heads, c.B, c.vocab);
    printf("data: %.2f GB weights + %.1f KB norms\n", g.w_bytes / kGiB, g.small_bytes / 1024.0);
    return 0;
  }
  G4mHeader h = G4mHeader::read(path);
  std::string why;
  if (std::string v = find_vision_file(path, h, &why); !v.empty())
    printf("vision: %s%s\n", v.c_str(), why.empty() ? "" : (" (" + why + ")").c_str());
  printf("provenance: %s\n", h.provenance.dump().c_str());
  printf("data: %.2f GB, tokenizer %.1f MB, %zu tensors\n", h.data_len / kGiB, h.tok_len / kMiB, h.tensors.size());
  std::map<std::string, std::pair<int, double>> by_spec;
  double params = 0;
  for (auto& [n, t] : h.tensors) {
    if (!t.quantized) continue;
    auto& e = by_spec[t.spec.str()];
    e.first++;
    e.second += (double)t.rows * t.cols;
    params += (double)t.rows * t.cols;
  }
  for (auto& [s, e] : by_spec) printf("  %-10s %4d tensors  %.2fB params\n", s.c_str(), e.first, e.second / 1e9);
  printf("  %.2fB quantized params, %.3f bits/weight overall\n", params / 1e9, h.data_len * 8.0 / params);
  return 0;
}

int cmd_preprocess(const Args& a) {
  G4_CHECK(a.pos.size() == 1, "usage: metal-g4 preprocess IMAGE [--image-tokens 280] [-o OUT.bin]");
  VisionConfig vc;  // the verified Gemma 4 tower shape
  const int budget = a.geti("--image-tokens", vc.default_soft_tokens);
  RgbImage img;
  double t0 = now_s();
  try {
    img = load_image(a.pos[0]);
  } catch (const std::exception& e) {
    die("%s: %s", a.pos[0].c_str(), e.what());
  }
  double t1 = now_s();
  ImagePatches p;
  try {
    p = preprocess_image(img, vc, budget);
  } catch (const std::exception& e) {
    die("%s: %s", a.pos[0].c_str(), e.what());
  }
  double t2 = now_s();
  printf("%dx%d -> %dx%d: %d x %d patches, %d soft tokens (decode %.1f ms, resize %.1f ms)\n", img.w, img.h,
         p.resized.w, p.resized.h, p.pw, p.ph, p.n_soft, (t1 - t0) * 1e3, (t2 - t1) * 1e3);
  if (a.flag("-o")) {
    std::ofstream f(a.get("-o"), std::ios::binary);
    int32_t hdr[5] = {p.ph, p.pw, p.n_soft, p.resized.h, p.resized.w};
    f.write((const char*)hdr, sizeof hdr);
    f.write((const char*)p.resized.px.data(), (std::streamsize)p.resized.px.size());
    G4_CHECK(f.good(), "cannot write %s", a.get("-o").c_str());
  }
  return 0;
}

int cmd_vision_features(const Args& a) {
  G4_CHECK(a.flag("--vision") && (a.flag("-m") || a.get("--vision") != "1") && a.flag("--image"),
           "usage: metal-g4 vision-features --vision FILE --image IMAGE [--image-tokens 280] [-o OUT.bin] [-m MODEL]");
  const int budget = a.geti("--image-tokens", 280);
  // With -m the tower runs inside an Engine on buffers lent by the text model; a text prefill
  // first fills them with unrelated data (checks that the tower keeps nothing in them).
  std::unique_ptr<Engine> eng;
  std::unique_ptr<VisionTower> own;
  VisionTower* tower;
  if (a.flag("-m")) {
    eng = std::make_unique<Engine>(engine_opts(a));
    tower = eng->vision();
    std::vector<int> ids(600);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = 1000 + (int)(i * 7919 % 200000);
    eng->forward(ids.data(), (int)ids.size(), true);
  } else {
    own = VisionTower::open(vision_file(a.get("--vision")), budget, true);
    tower = own.get();
  }
  RgbImage img;
  ImagePatches p;
  double t0 = now_s();
  try {
    img = load_image(a.get("--image"));
    p = preprocess_image(img, tower->config(), budget);
  } catch (const std::exception& e) {
    die("%s: %s", a.get("--image").c_str(), e.what());
  }
  const double t_pre = now_s() - t0;
  double best = 1e9, wall = 1e9;
  for (int r = 0; r < std::max(1, a.geti("--runs", 1)); ++r) {
    double gpu_s = 0, t1 = now_s();
    tower->encode(p, &gpu_s);
    best = std::min(best, gpu_s);
    wall = std::min(wall, now_s() - t1);
  }
  std::vector<float> f = tower->features();
  double ss = 0;
  for (float v : f) ss += (double)v * v;
  printf("%dx%d -> %d patches -> %d soft tokens; preprocess %.1f ms, tower %.1f ms GPU (%.1f ms wall); rms %.4f\n",
         img.w, img.h, p.n_patches(), p.n_soft, t_pre * 1e3, best * 1e3, wall * 1e3, sqrt(ss / f.size()));
  if (a.flag("-o")) {
    std::ofstream o(a.get("-o"), std::ios::binary);
    int32_t hdr[2] = {p.n_soft, tower->config().text_hidden};
    o.write((const char*)hdr, sizeof hdr);
    o.write((const char*)f.data(), (std::streamsize)(f.size() * 4));
    G4_CHECK(o.good(), "cannot write %s", a.get("-o").c_str());
  }
  return 0;
}

int cmd_tokenize(const Args& a) {
  Tokenizer tok;
  if (a.flag("--tokenizer")) {
    std::ifstream f(a.get("--tokenizer"));
    std::stringstream ss;
    ss << f.rdbuf();
    tok.load_hf(ss.str());
  } else {
    const std::string mp = model_path(a.get("-m"));
    G4mHeader h = G4mHeader::read(mp);
    std::vector<uint8_t> blob(h.tok_len);
    std::ifstream f(mp, std::ios::binary);
    f.seekg((std::streamoff)h.tok_offset);
    f.read((char*)blob.data(), (std::streamsize)blob.size());
    tok.load_blob(blob.data(), blob.size());
  }
  std::string text;
  for (size_t i = 0; i < a.pos.size(); ++i) text += (i ? " " : "") + a.pos[i];
  std::vector<int> ids = tok.encode(text);
  for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? " " : "", ids[i]);
  printf("\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    help_overview();
    return 0;
  }
  std::string cmd = argv[1];
  if (cmd == "help" || cmd == "-h" || cmd == "--help") {
    if (argc > 2) return help_command(argv[2]);
    help_overview();
    return 0;
  }
  if (cmd == "version" || cmd == "--version") {
    printf("metal-g4 %s\n", kVersion);
    return 0;
  }
  try {
    Args a = parse(argc, argv, 2);
    if (a.flag("--help") || a.flag("-h")) return help_command(cmd);
    check_options(cmd, a);
    if (cmd == "convert") {
      G4_CHECK(!a.pos.empty(), "usage: metal-g4 convert <hf-repo|dir> [-o model.g4m] [--quant q4]");
      ConvertOptions o;
      o.source = a.pos[0];
      const std::string qarg = a.get("--quant", "q4");
      o.kquant = qarg == "q4k" || qarg == "Q4K";
      o.bits = o.kquant ? 4 : parse_bits(qarg);
      o.output = a.get("-o");
      if (o.output.empty()) {  // models/<repo name>-q<bits>.g4m
        std::string name = o.source;
        while (!name.empty() && name.back() == '/') name.pop_back();
        if (size_t at = name.find('@'); at != std::string::npos) name = name.substr(0, at);
        if (size_t sl = name.rfind('/'); sl != std::string::npos) name = name.substr(sl + 1);
        std::filesystem::create_directories(data_path("models"));
        o.output = data_path(o.kquant ? strf("models/%s-q4k.g4m", name.c_str())
                                      : strf("models/%s-q%d.g4m", name.c_str(), o.bits));
      }
      o.group = a.geti("--group", 0);
      if (a.flag("--embed-quant")) o.embed_bits = parse_bits(a.get("--embed-quant"));
      o.allow_qat = !a.flag("--no-qat");
      o.imatrix = a.get("--imatrix");
      o.legacy_search = a.flag("--legacy-quant");
      // --override "down=q6,qkv@0-5=q8"
      std::stringstream ov(a.get("--override"));
      for (std::string item; std::getline(ov, item, ',');) {
        auto eq = item.find('=');
        G4_CHECK(eq != std::string::npos, "--override expects class=qN items, got '%s'", item.c_str());
        o.overrides.emplace_back(item.substr(0, eq), parse_bits(item.substr(eq + 1)));
      }
      convert_model(o);
      if (!a.flag("--no-vision") && has_vision_tower(o.source)) {
        const std::string vp = default_vision_path(o.source);
        bool have = false;
        try {
          have = std::filesystem::exists(vp) && G4vHeader::read(vp).provenance.str_or("source", "") == o.source;
        } catch (const std::exception&) {
        }
        if (have) log_info("vision tower: %s is already there", vp.c_str());
        else convert_vision(o.source, vp);
      }
      return 0;
    }
    if (cmd == "convert-drafter") {
      G4_CHECK(a.pos.size() == 1, "usage: metal-g4 convert-drafter <hf-repo|dir> [-o file.g4d]");
      convert_drafter(a.pos[0], a.get("-o", default_drafter_path(a.pos[0])));
      return 0;
    }
    if (cmd == "convert-vision") {
      G4_CHECK(a.pos.size() == 1, "usage: metal-g4 convert-vision <hf-repo|dir> [-o file.g4v]");
      convert_vision(a.pos[0], a.get("-o", default_vision_path(a.pos[0])));
      return 0;
    }
    if (cmd == "preprocess") return cmd_preprocess(a);
    if (cmd == "vision-features") return cmd_vision_features(a);
    if (cmd == "run") return cmd_run(a);
    if (cmd == "serve") {
      // Resource saver: libmalloc keeps freed large blocks (prompt-cache staging buffer, tokenizer
      // tables) cached, so an unloaded server would still hold ~100 MB instead of ~10 MB.
      // MallocLargeCache=0 turns that cache off but is only read at process start (undocumented,
      // long-standing; ignored if it ever goes away), so serve re-executes itself once with it.
      if (a.getf("--unload-after", 10) > 0 && !getenv("MallocLargeCache")) {
        char exe[4096];
        uint32_t n = sizeof exe;
        setenv("MallocLargeCache", "0", 1);
        if (_NSGetExecutablePath(exe, &n) == 0) execv(exe, argv);  // returns only on failure
      }
      return cmd_serve(a);
    }
    if (cmd == "chat-template") return cmd_chat_template(a);
    if (cmd == "calib") return cmd_calib(a);
    if (cmd == "quant-alloc") {  // per-tensor bit allocation under a size budget
      G4_CHECK(!a.pos.empty() && a.flag("--imatrix") && a.flag("--budget"),
               "usage: metal-g4 quant-alloc <hf-repo|dir> --imatrix stats.g4im --budget 0.5G [--rows 256]");
      quant_alloc(a.pos[0], a.get("--imatrix"), (double)parse_size(a.get("--budget")), a.geti("--rows", 256));
      return 0;
    }
    if (cmd == "quant-eval") {  // research: compare 4-bit formats (convert/quant_eval.cpp)
      G4_CHECK(!a.pos.empty() && a.flag("--imatrix"), "usage: metal-g4 quant-eval <hf-repo|dir> --imatrix stats.g4im [--layers 0,30,59] [--rows 512]");
      quant_eval(a.pos[0], a.get("--imatrix"), a.get("--layers", "0,15,30,45,59"), a.geti("--rows", 512));
      return 0;
    }
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "mtp-eval") return cmd_mtp_eval(a);
    if (cmd == "spec-check") return cmd_spec_check(a);
    if (cmd == "info") return cmd_info(a);
    if (cmd == "models") return cmd_models(a);
    if (cmd == "rm") return cmd_rm(a);
    if (cmd == "logits") return cmd_logits(a);
    if (cmd == "ppl") return cmd_ppl(a);
    if (cmd == "tokenize") return cmd_tokenize(a);
    return unknown_command(cmd);
  } catch (const std::exception& e) {
    fprintf(stderr, "%s %s\n", term::bad(stderr, "error:").c_str(), e.what());
    return 1;
  }
}
