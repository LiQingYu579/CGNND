#include "call_graph_builder.hpp"
#include <llvm/IR/Instructions.h>
#include <iostream>
void add_call_edges_to_graph(const IRFunction& func, IRFileGraph& g){
    for(auto* bb : func.basic_blocks){
        for(auto& inst : *bb){
            if(auto* call = llvm::dyn_cast<llvm::CallInst>(&inst)){
                llvm::Function* callee = call->getCalledFunction();
                if(callee && !callee->isDeclaration()){
                    std::string caller = func.name;
                    std::string callee_name = callee->getName().str();
                    g.add_inter_func_edge(caller, callee_name, "call");
                    std::cout << "[CG] " << caller << "->" << callee_name << std::endl;
                }
            }
        }
    }
}