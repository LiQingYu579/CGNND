#include "ir_preprocess.hpp"
#include <regex>
#include <algorithm>

std::string preprocess_ir_statement(const std::string& raw_ir_line) {
    std::string line = raw_ir_line;

    // 去除换行和缩进
    line.erase(std::remove(line.begin(), line.end(), '\n'), line.end());
    line.erase(std::remove(line.begin(), line.end(), '\r'), line.end());
    line = std::regex_replace(line, std::regex("^\\s+|\\s+$"), "");

    // 替换 %变量 → <ID>
    line = std::regex_replace(line, std::regex("%[\\w.]+"), "<ID>");
    // 替换立即数数字 → <NUM>
    line = std::regex_replace(line, std::regex("\\b\\d+\\b"), "<NUM>");

    // 替换 @全局变量或函数 → <GLOBAL>
    line = std::regex_replace(line, std::regex("@[\\w.]+"), "<GLOBAL>");

    // 去掉逗号
    line = std::regex_replace(line, std::regex(","), "");

    // 多空格合一
    line = std::regex_replace(line, std::regex("\\s+"), " ");

    return line;
}