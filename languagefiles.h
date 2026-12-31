#pragma once
#include <iostream>
#include <string>
#include <fstream>
#include <vector>

std::vector<std::string> ReadFromFile(std::string source)
{
	std::string text = "";

	std::ifstream file(source);

	if (!file.is_open())
	{
		std::cerr << "Error: Could not open the file!" << std::endl;
		return { "" };
	}
	std::vector<std::string> lines;
	std::string line;

	while (std::getline(file, line))
	{
		lines.push_back(line);
	}
	file.close();
	return lines;
}