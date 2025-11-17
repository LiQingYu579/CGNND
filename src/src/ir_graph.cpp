#include "ir_graph.hpp"
#include <iostream>

IRGraph::IRGraph(const std::string& name) : func_name(name) {}

void IRGraph::add_node(const std::string& id, const std::string& type, const std::string& stmt) {
    // 这个方法现在可以内部调用 add_node_object
    IRNode node(id, type, stmt);
    // 如果是旧的简单类型，可能需要在这里填充一些默认的 attributes
    // 或者，推荐直接在 build_full_cpg 中创建完整的 IRNode 对象，然后调用 add_node_object
    this->node_map[id] = node;
}

void IRGraph::add_edge(const std::string& from, const std::string& to, const std::string& label) {
    edges.emplace_back(from, to, label);
}
void IRGraph::add_node_object(const IRNode& node_obj) {
    this->node_map[node_obj.id] = node_obj;
}