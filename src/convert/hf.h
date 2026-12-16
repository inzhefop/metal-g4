// Resolve a Hugging Face repo id ("google/gemma-4-31B-it", optionally "@revision") or a local
// directory into a local directory holding config.json, tokenizer.json and *.safetensors.
// Downloads go to <source dir>/cache/hf/<org>/<repo> and resume if interrupted.
// Uses $HF_TOKEN for gated/private repos.
#pragma once
#include <string>

namespace g4 {

std::string hf_resolve(const std::string& repo_or_dir);

}  // namespace g4
