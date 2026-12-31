#pragma once

#include <fstream>
#include <iostream>
#include <string>
#include <filesystem>
#include "matrix.h"
#include <vector>

bool saveMatrixToStorage(const std::string& folderName, const std::string& versionName, const std::string& name, Matrix mat)
{
    std::string dirpath = "matrix_store/" + folderName + "/" + versionName;

    std::filesystem::create_directories(dirpath);

    std::string filepath = dirpath +  "/" + name + ".bin";
    std::ofstream file(filepath, std::ios::binary);
    if (!file.is_open()) return false;

    int rows = mat.getRows();
    int cols = mat.getColumns();

    file.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    file.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    file.write(reinterpret_cast<const char*>(mat.getMatrixData().data()), mat.getMatrixData().size() * sizeof(double));
    return true;
}
bool saveEpochNumberAsBinary(const std::string& folderName, const std::string& versionName, int epochs)
{
    std::string dirpath = "matrix_store/" + folderName + "/" + versionName;

    std::filesystem::create_directories(dirpath);

    std::string filepath = dirpath + "/epochs.bin";
    std::ofstream file(filepath, std::ios::binary);
    if (!file.is_open()) return false;

    file.write(reinterpret_cast<const char*>(&epochs), sizeof(epochs));
    return true;
}
Matrix loadFromStorage(const std::string& folderName, const std::string& versionName, const std::string& name, int rows, int cols)
{
    std::string filepath = "matrix_store/" + folderName + "/" + versionName + "/" + name + ".bin";

    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) return Matrix();

    file.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    file.read(reinterpret_cast<char*>(&cols), sizeof(cols));

    std::vector<double> data(rows * cols);
    file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(double));
    return Matrix(data, rows, cols);
}
int loadEpochsFromStorage(const std::string& folderName, const std::string& versionName)
{
    int epochs = 0;
    std::string filepath = "matrix_store/" + folderName + "/" + versionName + "/epochs.bin";

    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) return 0;

    file.read(reinterpret_cast<char*>(&epochs), sizeof(epochs));

    return epochs;
}

std::vector<std::string> getNetworkNames()
{
    std::vector<std::string> folderNames;
    std::string path = "matrix_store/"; // Change to your folder path

    // Check if the path is a valid directory
    if (!std::filesystem::exists(path) || !std::filesystem::is_directory(path)) {
        std::cout << "Invalid directory path.\n";
        return {};
    }

    // Loop through the directory entries
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        // Check if it is a regular file and has a .bin extension
        if (entry.is_directory()) {
            folderNames.push_back(entry.path().filename().string());
        }
    }
    return folderNames;
}

std::vector<std::string> getVersionsFromName(std::string name)
{
    std::vector<std::string> folderNames;
    std::string path = "matrix_store/" + name + "/"; // Change to your folder path

    // Check if the path is a valid directory
    if (!std::filesystem::exists(path) || !std::filesystem::is_directory(path)) {
        std::cout << "Invalid directory path.\n";
        return {};
    }

    // Loop through the directory entries
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        // Check if it is a regular file and has a .bin extension
        if (entry.is_directory()) {
            folderNames.push_back(entry.path().filename().string());
        }
    }
    return folderNames;
}