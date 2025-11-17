#pragma once
#include "ir_graph.hpp"
#include <unordered_map>
#include <string>

// 打印单个图的结构信息
void print_graph_statistics(const IRGraph& g);

// 批量打印多个图的统计信息
void print_all_statistics(const std::unordered_map<std::string, IRGraph>& graphs);
