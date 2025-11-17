#pragma once
#include "ir_graph.hpp"
#include <string>

// 将图导出为 DOT 文件（Graphviz 格式）
void export_graph_to_dot(const IRGraph& graph, const std::string& filepath);

void export_allG_to_dot(const std::unordered_map<std::string, IRFileGraph>& graph_map,const std::string& root_path);