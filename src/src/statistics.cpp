#include "statistics.hpp"
#include "ir_graph.hpp"

#include <iostream>
#include <unordered_map>
#include <set>

void print_graph_statistics(const IRGraph& g) {
    std::cout << "Graph: " << g.func_name << std::endl;
    std::cout << "  Total Nodes: " << g.node_map.size() << std::endl;

    std::size_t edge_total = g.edges.size();
    std::unordered_map<std::string, int> edge_type_count;

    for (const auto& [src, dst, label] : g.edges) {
        edge_type_count[label]++;
    }

    std::cout << "  Total Edges: " << edge_total << std::endl;
    for (const auto& [label, count] : edge_type_count) {
        std::cout << "    [" << label << "]: " << count << std::endl;
    }

    std::cout << "----------------------------------" << std::endl;
}

void print_all_statistics(const std::unordered_map<std::string, IRGraph>& graphs) {
    for (const auto& [name, g] : graphs) {
        print_graph_statistics(g);
    }
}
