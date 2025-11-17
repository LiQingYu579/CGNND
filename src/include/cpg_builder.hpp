#pragma once
#include "ir_parser.hpp"
#include "ir_graph.hpp"

IRGraph build_full_cpg(const IRFunction& func);
std::unordered_map<std::string, IRGraph> build_all_cpgs(const std::vector<IRFunction>& funcs);
std::unordered_map<std::string, IRFileGraph> build_all_file_cpgs(const std::vector<IRModuleUnit>& modules);