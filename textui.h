#pragma once
#include <iostream>
#include <string>
#include <cctype>
#include <iomanip>
#include <vector>

void printStringList(std::vector<std::string> strList)
{
	for (int i = 0; i < strList.size(); i++)
	{
		std::cout << strList[i] << std::endl;
	}
}

std::string ToLower(std::string text)
{
    for (char &c : text) {
        c = std::tolower(static_cast<unsigned char>(c));
    }
    return text;
}

void ClearScreen()
{
    std::cout << "\x1B[2J\x1B[H";
}
std::string Prompt(const std::string& question)
{
    std::string ans;
    std::cout << question << " ";
    std::cin >> ans;
    return ans;
}
bool CheckAnswer(const std::string& typedAnswer, const std::string& actualAnswer)
{
    std::string lowerTAns = ToLower(typedAnswer);
    std::string lowerAAns = ToLower(actualAnswer);
    return lowerTAns == lowerAAns;
}
bool YesNoPrompt(const std::string& question)//true is yes, false is no
{
    std::string answer = Prompt(question + " (y/n)");
    return CheckAnswer(answer, "y");
}

void PrintDesmosDataset(std::vector<double> inputs, std::vector<double> outputs)
{
    std::cout << "Paste this dataset into desmos to view it" << std::endl;
    std::cout << "[";
    for (int i = 0; i < inputs.size(); i++)
    {
        if (i > 0) std::cout << ", ";
        std::cout << "(" << inputs[i] << ", " << std::fixed << std::setprecision(4) << outputs[i] << ")";
    }
    std::cout << "]" << std::endl;
}