# pragma once
#include "ir_parser.hpp"
#include "ir_graph.hpp"

void add_call_edges_to_graph(const IRFunction& func, IRFileGraph& g);