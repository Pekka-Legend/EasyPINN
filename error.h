#pragma once
#include <iostream>
#include <string>

void ThrowError(std::string name, int location, int lineNumber)
{
	std::string errorLoc = "UNKNOWN";
	if (location == 0) errorLoc = "LEXER";
	if (location == 1) errorLoc = "PARSER";
	if (location == 2) errorLoc = "RUNTIME";

	std::cerr << errorLoc << " ERROR (Line " << lineNumber << ") - " << name << "\n";
	std::exit(1);
}