#pragma once
#include <string>

namespace g4 {

// metal-g4 quant-eval: activation-weighted quantization error of candidate 4-bit formats on sampled rows
// of the given layers (see quant_eval.cpp).
void quant_eval(const std::string& source, const std::string& imatrix, const std::string& layers_csv, int rows_max);

// metal-g4 quant-alloc: choose per-tensor precisions (q4k / q5 / q6, embedding q6 / q8) under an extra-size
// budget by measured error reduction per byte; prints the matching convert flags.
void quant_alloc(const std::string& source, const std::string& imatrix, double budget_bytes, int rows_max);

}  // namespace g4
