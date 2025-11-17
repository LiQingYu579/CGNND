#pragma once
#include <string>

// 对 LLVM IR 指令语句做清洗，统一变量名、去缩进、去逗号等
std::string preprocess_ir_statement(const std::string& raw_ir_line);