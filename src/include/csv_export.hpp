#pragma once
#include "ir_graph.hpp"
#include <string>
#include <unordered_map>

// Export graphs into CSVs for each function
void export_file_graphs_to_csv(const std::unordered_map<std::string, IRFileGraph>& file_graph_map, const std::string& base_output_dir);
