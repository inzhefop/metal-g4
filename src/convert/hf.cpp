#include "convert/hf.h"

#include <curl/curl.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

#include "util/common.h"
#include "util/json.h"

namespace fs = std::filesystem;

namespace g4 {

namespace {

struct Curl {
  CURL* h;
  curl_slist* headers = nullptr;
  Curl() {
    static bool inited = (curl_global_init(CURL_GLOBAL_DEFAULT), true);
    (void)inited;
    h = curl_easy_init();
    curl_easy_setopt(h, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(h, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(h, CURLOPT_USERAGENT, "metal-g4/0.1");
    curl_easy_setopt(h, CURLOPT_LOW_SPEED_LIMIT, 1024L);  // abort if < 1 KB/s ...
    curl_easy_setopt(h, CURLOPT_LOW_SPEED_TIME, 60L);     // ... for 60 s, then retry
    if (const char* tok = getenv("HF_TOKEN")) {
      headers = curl_slist_append(headers, (std::string("Authorization: Bearer ") + tok).c_str());
      curl_easy_setopt(h, CURLOPT_HTTPHEADER, headers);
    }
  }
  ~Curl() {
    curl_slist_free_all(headers);
    curl_easy_cleanup(h);
  }
};

size_t to_string(char* p, size_t sz, size_t n, void* ud) {
  ((std::string*)ud)->append(p, sz * n);
  return sz * n;
}

std::string http_get(const std::string& url) {
  Curl c;
  std::string body;
  curl_easy_setopt(c.h, CURLOPT_URL, url.c_str());
  curl_easy_setopt(c.h, CURLOPT_WRITEFUNCTION, to_string);
  curl_easy_setopt(c.h, CURLOPT_WRITEDATA, &body);
  CURLcode rc = curl_easy_perform(c.h);
  G4_CHECK(rc == CURLE_OK, "GET %s failed: %s (set HF_TOKEN for gated repos)", url.c_str(), curl_easy_strerror(rc));
  return body;
}

struct Progress {
  std::string name;
  int64_t total;
  int64_t base;
  double t0, last = 0;
};

int on_progress(void* ud, curl_off_t, curl_off_t now, curl_off_t, curl_off_t) {
  auto* p = (Progress*)ud;
  double t = now_s();
  if (t - p->last < 0.5) return 0;
  p->last = t;
  double got = (double)(p->base + now);
  double rate = now / std::max(1e-3, t - p->t0);
  fprintf(stderr, "\r  %-36s %6.2f / %6.2f GB  %6.1f MB/s   ", p->name.c_str(), got / kGiB, p->total / kGiB, rate / kMiB);
  return 0;
}

void download(const std::string& url, const fs::path& dst, int64_t expected) {
  if (fs::exists(dst) && (int64_t)fs::file_size(dst) == expected) return;
  for (int attempt = 0; attempt < 20; ++attempt) {
    int64_t have = fs::exists(dst) ? (int64_t)fs::file_size(dst) : 0;
    if (have == expected) break;
    if (have > expected) {
      fs::remove(dst);
      have = 0;
    }
    FILE* f = fopen(dst.c_str(), have ? "ab" : "wb");
    G4_CHECK(f, "cannot write %s", dst.c_str());
    Curl c;
    Progress pr{dst.filename().string(), expected, have, now_s()};
    curl_easy_setopt(c.h, CURLOPT_URL, url.c_str());
    curl_easy_setopt(c.h, CURLOPT_WRITEDATA, f);
    curl_easy_setopt(c.h, CURLOPT_RESUME_FROM_LARGE, (curl_off_t)have);
    curl_easy_setopt(c.h, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(c.h, CURLOPT_XFERINFOFUNCTION, on_progress);
    curl_easy_setopt(c.h, CURLOPT_XFERINFODATA, &pr);
    CURLcode rc = curl_easy_perform(c.h);
    fclose(f);
    fprintf(stderr, "\n");
    if (rc == CURLE_OK) continue;
    log_info("  download error (%s), retrying...", curl_easy_strerror(rc));
  }
  G4_CHECK(fs::exists(dst) && (int64_t)fs::file_size(dst) == expected, "download of %s did not complete",
           url.c_str());
}

bool wanted(const std::string& path) {
  if (path.find('/') != std::string::npos) return false;  // top-level files only
  static const char* names[] = {"config.json",           "generation_config.json", "tokenizer.json",
                                "tokenizer_config.json", "chat_template.jinja",    "model.safetensors.index.json",
                                "processor_config.json"};
  for (auto* n : names)
    if (path == n) return true;
  return path.size() > 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0;
}

}  // namespace

std::string hf_resolve(const std::string& spec) {
  if (fs::is_directory(spec)) return spec;
  std::string repo = spec, rev = "main";
  if (auto at = spec.find('@'); at != std::string::npos) {
    repo = spec.substr(0, at);
    rev = spec.substr(at + 1);
  }
  G4_CHECK(std::count(repo.begin(), repo.end(), '/') == 1, "'%s' is neither a directory nor an org/repo id",
           spec.c_str());

  fs::path dir = fs::path(data_path("cache/hf")) / repo;
  if (rev != "main") dir += "@" + rev;
  fs::create_directories(dir);

  // A completed download leaves a manifest; if every listed file is present at its recorded size,
  // use the cache without touching the network (delete .g4-manifest to force a re-check).
  const fs::path manifest = dir / ".g4-manifest";
  if (fs::exists(manifest)) {
    std::ifstream mf(manifest);
    std::string name;
    int64_t size;
    bool ok = true;
    int n = 0;
    while (mf >> name >> size) {
      ok &= fs::exists(dir / name) && (int64_t)fs::file_size(dir / name) == size;
      ++n;
    }
    if (ok && n > 0) {
      log_info("using cached %s (%s)", repo.c_str(), dir.c_str());
      return dir.string();
    }
  }

  log_info("resolving %s (%s) -> %s", repo.c_str(), rev.c_str(), dir.c_str());
  Json tree = Json::parse(http_get("https://huggingface.co/api/models/" + repo + "/tree/" + rev));
  int64_t total = 0;
  std::vector<std::pair<std::string, int64_t>> files;
  for (auto& e : tree.arr()) {
    if (e.str_or("type", "") != "file") continue;
    std::string p = e["path"].str();
    if (!wanted(p)) continue;
    int64_t size = e.find("lfs") ? e["lfs"]["size"].i64() : e["size"].i64();
    files.emplace_back(p, size);
    total += size;
  }
  G4_CHECK(!files.empty(), "%s has no safetensors/config files", repo.c_str());
  log_info("  %zu files, %.2f GB", files.size(), total / kGiB);
  for (auto& [p, size] : files)
    download("https://huggingface.co/" + repo + "/resolve/" + rev + "/" + p, dir / p, size);
  std::ofstream mf(manifest);
  for (auto& [p, size] : files) mf << p << ' ' << size << '\n';
  return dir.string();
}

}  // namespace g4
