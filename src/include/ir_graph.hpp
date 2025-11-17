#pragma once
#include <string>
#include <vector>
#include <tuple>
#include <unordered_set>
#include <unordered_map>
#include "ir_node.hpp"
struct IRGraph {
    std::string func_name;
    std::unordered_map<std::string,IRNode> node_map;
    std::vector<std::tuple<std::string, std::string, std::string>> edges;
    IRGraph() = default;
    IRGraph(const std::string& name);
    

    void add_node(const std::string& id, const std::string& type,const std::string& stmt = "");
    void add_node_object(const IRNode& node_obj);
    void add_edge(const std::string& from, const std::string& to, const std::string& label);
};

struct IRFileGraph {
    std::string file_path;  // 模块路径（或唯一 ID）
    std::string problem_id;
    // 函数名 → 子图
    std::unordered_map<std::string, IRGraph> function_graphs;
    // 文件级的结构依赖
    std::vector<std::tuple<std::string, std::string, std::string>> inter_func_edges;

    IRFileGraph() = default;
    IRFileGraph(const std::string& path,const std::string& prob_id="") : file_path(path),problem_id(prob_id) {}

    void add_function_graph(const IRGraph& g) {
        function_graphs[g.func_name] = g;
    }

    void add_inter_func_edge(const std::string& from_func, const std::string& to_func, const std::string& label) {
        inter_func_edges.emplace_back(from_func, to_func, label);
    }
};
