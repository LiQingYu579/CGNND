#include <string>

namespace NodeAttributes {
    const std::string Opcode = "opcode";
    const std::string ProcessedText = "processed_text"; // 预处理后的指令文本
    const std::string RawText = "raw_text";             // 原始指令文本
    const std::string LlvmType = "llvm_type";           // LLVM 类型字符串
    const std::string Value = "value";                  // 常量/参数等的具体值或名称
    const std::string Name = "name";                    // 函数参数名、全局变量名
    const std::string ArgNo = "arg_no";                 // 函数参数索引
    const std::string InstructionCount = "instruction_count"; // BB 内指令数
}


struct IRNode {
    std::string id;           // inst_1234
    std::string type;         // inst / bb / val
    std::string statement;    // 原始指令字符串
    std::unordered_map<std::string, std::string> attributes;

    IRNode(std::string i = "", std::string t = "", std::string s = "") : 
        id(std::move(i)), type(std::move(t)), statement(std::move(s)) {}
};