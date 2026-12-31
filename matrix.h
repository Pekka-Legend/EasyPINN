#pragma once
#include <Eigen/Core>
#include <Eigen/LU>
#include <vector>
#include <iostream>
#include <stdexcept>
#include <random>
#include <cmath>
#include <string>

using RowMajorMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
class Vector
{
private:
	std::vector<double> vect;
public:
	Vector()
	{

	}
	Vector(std::vector<double> inVect)
	{
		vect = inVect;
	}
	void setVector(std::vector<double> newVector)
	{
		vect = newVector;
	}
	const std::vector<double>& getVector() const
	{
		return vect;
	}
	std::vector<double>& getVectorRef()
	{
		return vect;
	}
	int size()
	{
		return vect.size();
	}
};

class Matrix
{
private:
public:
	RowMajorMatrix mat;
	Matrix() = default;
	Matrix(int rows, int cols) : mat(RowMajorMatrix::Zero(rows, cols)) {}
	Matrix(RowMajorMatrix&& m) : mat(std::move(m)) {}
	Matrix(const RowMajorMatrix& m) : mat(m) {}

	template <typename Derived>
	Matrix(const Eigen::MatrixBase<Derived>& expr) : mat(expr) {}

	template <typename Derived>
	Matrix(const Eigen::ArrayBase<Derived>& expr) : mat(expr.matrix()) {}


	Matrix(const std::vector<double>& newMat, int newRows, int newColumns)
	{
		if (newRows > 0 && newColumns > 0)
		{
			mat = Eigen::Map<const RowMajorMatrix>(newMat.data(), newRows, newColumns);
		}
	}

	void setMatrix(const std::vector<double>& newMat, int newRows, int newColumns)
	{
		if (newRows > 0 && newColumns > 0)
		{	
			mat = Eigen::Map<const RowMajorMatrix>(newMat.data(), newRows, newColumns);
		}
		else
		{
			mat.resize(0, 0);
		}
	}
	void setMatrix(const Matrix& newMat)
	{
		mat = newMat.mat;
	}
	
	int getRows() const { return static_cast<int>(mat.rows());}
	int getColumns() const { return static_cast<int>(mat.cols());}
	int getSize() const { return static_cast<int>(mat.size());}
	double getAt(int row, int column) const {return mat(row, column);}
	void setAt(int row, int column, double val) { mat(row, column) = val;}
	std::vector<double> getMatrixData() const
	{
		return std::vector<double>(mat.data(), mat.data() + mat.size());
	}
	void printMatrix() const
	{
		std::cout << getColumns() << "x" << getRows() << " Matrix:\n" << mat << std::endl;
	}

	void printMatrixJSON(const std::string& name) const
	{
		std::string outMat;
		for (int i = 0; i < mat.size(); i++)
		{
			if (i > 0) outMat += ",";
			outMat += std::to_string(mat.data()[i]);
		}
		std::cout
			<< "{\"type\":\"matrix\","
			<< "\"name\":\"" << name << "\","
			<< "\"rows\":" << getRows() << ","
			<< "\"cols\":" << getColumns() << ","
			<< "\"data\":[" << outMat << "]"
			<< "}\n" << std::flush;
	}

	Vector getRowVector(int index) const
	{
		std::vector<double> vect(getColumns());
		for (int i = 0; i < getColumns(); i++) vect[i] = mat(index, i);
		return Vector(std::move(vect));
	}
	Vector getColumnVector(int index) const
	{
		std::vector<double> vect(getRows());
		for (int i = 0; i < getRows(); i++) vect[i] = mat(i, index);
		return Vector(std::move(vect));
	}

	Matrix SumColumns() const { return Matrix(mat.rowwise().sum());}
	void SumColumns(Matrix& out) { out.mat = mat.rowwise().sum();}
	Matrix SumRows() const { return Matrix(mat.colwise().sum());}
	void SumRows(Matrix& out) const { out.mat = mat.colwise().sum();}
	Matrix ExtractRow(int rowIdx) const {return Matrix(RowMajorMatrix(mat.row(rowIdx)));}
	void ExtractRow(int rowIdx, Matrix& out) const {out.mat = mat.row(rowIdx);}
	Matrix InsertRow(int totalRows, int rowIdx) const
	{
		RowMajorMatrix out = RowMajorMatrix::Zero(totalRows, mat.cols());
		out.row(rowIdx) = mat.row(0);
		return Matrix(std::move(out));
	}
	void InsertRow(int totalRows, int rowIdx, Matrix& out) const
	{
		out.mat.resize(totalRows, mat.cols());
		out.mat.setZero();
		out.mat.row(rowIdx) = mat.row(0);
	}

	Matrix BroadcastCols(int targetCols) const
	{
		return Matrix(mat.col(0).replicate(1, targetCols));
	}
	void BroadcastCols(int targetCols, Matrix& out) const
	{
		out.mat = mat.col(0).replicate(1, targetCols);
	}
	void addInPlace(const Matrix& other) {mat += other.mat;}
	void multiplyScalarInPlace(double scalar) {mat*= scalar;}
};

inline Matrix MultiplyMatrix(const Matrix& m1, const Matrix& m2)
{
	if (m1.getColumns() != m2.getRows()) throw std::runtime_error("Matrix size mismatch.");
	RowMajorMatrix out(m1.getRows(), m2.getColumns());
	out.noalias() = m1.mat * m2.mat;
	return Matrix(std::move(out));
}
inline void MultiplyMatrix(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	if (m1.getColumns() != m2.getRows()) throw std::runtime_error("Matrix size mismatch.");
	out.mat.noalias() = m1.mat * m2.mat;
}

inline Matrix Augment(const Matrix& m1, const Matrix& m2)
{
	if (m1.getRows() != m2.getRows()) throw std::runtime_error("Matrix size mismatch.");
	RowMajorMatrix out(m1.getRows(), m1.getColumns() + m2.getColumns());
	out << m1.mat, m2.mat;
	return Matrix(std::move(out));
}

inline void Augment(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	if (m1.getRows() != m2.getRows()) throw std::runtime_error("Matrix size mismatch.");
	out.mat.resize(m1.getRows(), m1.getColumns() + m2.getColumns());
	out.mat << m1.mat, m2.mat;
}


inline Matrix IdentityMatrix(int size)
{
	return Matrix(RowMajorMatrix::Identity(size, size));
}

inline void IdentityMatrix(int size, Matrix& out)
{
	out.mat = RowMajorMatrix::Identity(size, size);
}

inline Matrix InvertMatrix(const Matrix& m1)
{
	return Matrix(m1.mat.partialPivLu().inverse());
}
inline void InvertMatrix(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.partialPivLu().inverse();
}

inline Matrix ScalarAddMatrix(const Matrix& m1, double scalar)
{
	return Matrix(m1.mat.array() + scalar);
}
inline void ScalarAddMatrix(const Matrix& m1, double scalar, Matrix& out)
{
	out.mat = m1.mat.array() + scalar;
}
inline Matrix ScalarMultiplyMatrix(const Matrix& m1, double scalar)
{
	return Matrix(m1.mat * scalar);
}
inline void ScalarMultiplyMatrix(const Matrix& m1, double scalar, Matrix& out)
{
	out.mat = m1.mat * scalar;
}

inline Matrix AddMatrix(const Matrix& m1, const Matrix& m2)
{
	//if one of the matricies is a 1x1 (essentially just a scalar) we do scalar addition. this allows us to avoid creating a bunch of 0 matrices with matching dimensions for every Node during backward passes
	if (m1.getRows() == 1 && m1.getColumns() == 1)
	{
		return Matrix(m2.mat.array() + m1.getAt(0, 0));
	}
	if (m2.getRows() == 1 && m2.getColumns() == 1)
	{
		return Matrix(m1.mat.array() + m2.getAt(0, 0));
	}
	if (m1.getRows() == m2.getRows() && m1.getColumns() == 1)
	{
		return Matrix(m2.mat.colwise() + m1.mat.col(0));
	}
	if (m1.getRows() == m2.getRows() && m2.getColumns() == 1)
	{
		return Matrix(m1.mat.colwise() + m2.mat.col(0));
	}
	if (m1.getRows() == m2.getRows() && m1.getColumns() == m2.getColumns())
	{
		return Matrix(m1.mat + m2.mat);
	}

	throw std::runtime_error("Matrix size mismatch.");
}

inline void AddMatrix(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	//if one of the matricies is a 1x1 (essentially just a scalar) we do scalar addition. this allows us to avoid creating a bunch of 0 matrices with matching dimensions for every Node during backward passes
	if (m1.getRows() == 1 && m1.getColumns() == 1)
	{
		out.mat = m2.mat.array() + m1.getAt(0, 0);
	}
	else if (m2.getRows() == 1 && m2.getColumns() == 1)
	{
		out.mat = m1.mat.array() + m2.getAt(0, 0);
	}
	else if (m1.getRows() == m2.getRows() && m1.getColumns() == 1)
	{
		out.mat = m2.mat.colwise() + m1.mat.col(0);
	}
	else if (m1.getRows() == m2.getRows() && m2.getColumns() == 1)
	{
		out.mat = m1.mat.colwise() + m2.mat.col(0);
	}
	else if (m1.getRows() == m2.getRows() && m1.getColumns() == m2.getColumns())
	{
		out.mat = m1.mat + m2.mat;
	}
	else
	{
		throw std::runtime_error("Matrix size mismatch.");
	}
}

inline Matrix SubtractMatrix(const Matrix& m1, const Matrix& m2)
{
	if (m1.getRows() == 1 && m1.getColumns() == 1)
	{
		return Matrix(m1.getAt(0, 0) - m2.mat.array());
	}
	if (m2.getRows() == 1 && m2.getColumns() == 1)
	{
		return Matrix(m1.mat.array() - m2.getAt(0, 0));
	}
	if (m1.getRows() == m2.getRows() && m1.getColumns() == 1)
	{
		return Matrix((-m2.mat).colwise() + m1.mat.col(0));
	}
	if (m1.getRows() == m2.getRows() && m2.getColumns() == 1)
	{
		return Matrix(m1.mat.colwise() - m2.mat.col(0));
	}
	if (m1.getRows() == m2.getRows() && m1.getColumns() == m2.getColumns())
	{
		return Matrix(m1.mat - m2.mat);
	}

	throw std::runtime_error("Matrix size mismatch.");
}

inline void SubtractMatrix(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	if (m1.getRows() == 1 && m1.getColumns() == 1)
	{
		out.mat = m1.getAt(0, 0) - m2.mat.array();
	}
	else if (m2.getRows() == 1 && m2.getColumns() == 1)
	{
		out.mat = m1.mat.array() - m2.getAt(0, 0);
	}
	else if (m1.getRows() == m2.getRows() && m1.getColumns() == 1)
	{
		out.mat = (-m2.mat).colwise() + m1.mat.col(0);
	}
	else if (m1.getRows() == m2.getRows() && m2.getColumns() == 1)
	{
		out.mat = m1.mat.colwise() - m2.mat.col(0);
	}
	else if (m1.getRows() == m2.getRows() && m1.getColumns() == m2.getColumns())
	{
		out.mat = m1.mat - m2.mat;
	}
	else
	{
		throw std::runtime_error("Matrix size mismatch.");
	}
}

inline Matrix DivideMatrix(const Matrix& m1, const Matrix& m2)
{
	if (m1.getRows() == 1 && m1.getColumns() == 1)
		return Matrix(m1.getAt(0, 0) / m2.mat.array());
	if (m2.getRows() == 1 && m2.getColumns() == 1)
		return Matrix(m1.mat.array() / m2.getAt(0, 0));
	if (m1.getRows() == m2.getRows() && m1.getColumns() == 1)
		return Matrix((1.0 / m2.mat.array()).colwise() * m1.mat.col(0).array());
	if (m1.getRows() == m2.getRows() && m2.getColumns() == 1)
		return Matrix(m1.mat.array().colwise() / m2.mat.col(0).array());
	if (m1.getRows() == m2.getRows() && m1.getColumns() == m2.getColumns())
		return Matrix(m1.mat.array() / m2.mat.array());

	throw std::runtime_error("Matrix size mismatch.");
}

inline void DivideMatrix(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	if (m1.getRows() == 1 && m1.getColumns() == 1)
		out.mat = m1.getAt(0, 0) / m2.mat.array();
	else if (m2.getRows() == 1 && m2.getColumns() == 1)
		out.mat = m1.mat.array() / m2.getAt(0, 0);
	else if (m1.getRows() == m2.getRows() && m1.getColumns() == 1)
		out.mat = (1.0 / m2.mat.array()).colwise() * m1.mat.col(0).array();
	else if (m1.getRows() == m2.getRows() && m2.getColumns() == 1)
		out.mat = m1.mat.array().colwise() / m2.mat.col(0).array();
	else if (m1.getRows() == m2.getRows() && m1.getColumns() == m2.getColumns())
		out.mat = m1.mat.array() / m2.mat.array();
	else 
		throw std::runtime_error("Matrix size mismatch.");
}

template <typename Compare>
Matrix CompareMatrices(const Matrix& m1, const Matrix& m2, Compare comparison)
{
	bool firstIsScalar = (m1.getRows() == 1 && m1.getColumns() == 1);
	bool secondIsScalar = (m2.getRows() == 1 && m2.getColumns() == 1);

	int rows = (firstIsScalar && !secondIsScalar) ? m2.getRows() : m1.getRows();
	int cols = (firstIsScalar && !secondIsScalar) ? m2.getColumns() : m1.getColumns();

	if (!firstIsScalar && !secondIsScalar)
	{
		if (m1.getRows() != m2.getRows() || m1.getColumns() != m2.getColumns())
		{
			throw std::runtime_error("Matrix size mismatch in comparison");
		}
	}

	RowMajorMatrix out(rows, cols);
	for (int r = 0; r < rows; r++)
	{
		for (int c = 0; c < cols; c++)
		{
			double a = firstIsScalar ? m1.mat(0, 0) : m1.mat(r, c);
			double b = secondIsScalar ? m2.mat(0, 0) : m2.mat(r, c);
			out(r, c) = comparison(a, b) ? 1.0 : 0.0;
		}
	}
	return Matrix(std::move(out));
}
template <typename Compare>
void CompareMatrices(const Matrix& m1, const Matrix& m2, Compare comparison, Matrix& out)
{
	bool firstIsScalar = (m1.getRows() == 1 && m1.getColumns() == 1);
	bool secondIsScalar = (m2.getRows() == 1 && m2.getColumns() == 1);

	int rows = (firstIsScalar && !secondIsScalar) ? m2.getRows() : m1.getRows();
	int cols = (firstIsScalar && !secondIsScalar) ? m2.getColumns() : m1.getColumns();

	out.mat.resize(rows, cols);

	if (!firstIsScalar && !secondIsScalar)
	{
		if (m1.getRows() != m2.getRows() || m1.getColumns() != m2.getColumns())
		{
			throw std::runtime_error("Matrix size mismatch in comparison");
		}
	}

	for (int r = 0; r < rows; r++)
	{
		for (int c = 0; c < cols; c++)
		{
			double a = firstIsScalar ? m1.mat(0, 0) : m1.mat(r, c);
			double b = secondIsScalar ? m2.mat(0, 0) : m2.mat(r, c);
			out.mat(r, c) = comparison(a, b) ? 1.0 : 0.0;
		}
	}
}

inline Matrix GreaterMatrix(const Matrix& m1, const Matrix& m2)
{
	return CompareMatrices(m1, m2, [](double a, double b) { return a > b; });
}
inline Matrix LessMatrix(const Matrix& m1, const Matrix& m2)
{
	return CompareMatrices(m1, m2, [](double a, double b) { return a < b; });
}
inline Matrix GreaterEqualMatrix(const Matrix& m1, const Matrix& m2)
{
	return CompareMatrices(m1, m2, [](double a, double b) { return a >= b; });
}
inline Matrix LessEqualMatrix(const Matrix& m1, const Matrix& m2)
{
	return CompareMatrices(m1, m2, [](double a, double b) { return a <= b; });
}

inline void GreaterMatrix(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	CompareMatrices(m1, m2, [](double a, double b) { return a > b; }, out);
}
inline void LessMatrix(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	CompareMatrices(m1, m2, [](double a, double b) { return a < b; }, out);
}
inline void GreaterEqualMatrix(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	CompareMatrices(m1, m2, [](double a, double b) { return a >= b; }, out);
}
inline void LessEqualMatrix(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	CompareMatrices(m1, m2, [](double a, double b) { return a <= b; }, out);
}

inline Matrix LnMatrix(const Matrix& m1)
{
	return Matrix(m1.mat.array().log().matrix());
}
inline Matrix ExpMatrix(const Matrix& m1)
{
	return Matrix(m1.mat.array().exp().matrix());
}
inline Matrix PowMatrix(const Matrix& m1, double p)
{
	return Matrix(m1.mat.array().pow(p).matrix());
}


inline void LnMatrix(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.array().log().matrix();
}
inline void ExpMatrix(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.array().exp().matrix();
}
inline void PowMatrix(const Matrix& m1, double p, Matrix& out)
{
	out.mat = m1.mat.array().pow(p).matrix();
}

inline Matrix SinMatrix(const Matrix& m1)
{
	return Matrix(m1.mat.array().sin().matrix());
}
inline Matrix CosMatrix(const Matrix& m1)
{
	return Matrix(m1.mat.array().cos().matrix());
}
inline Matrix TanMatrix(const Matrix& m1)
{
	return Matrix(m1.mat.array().tan().matrix());
}
inline Matrix TanhMatrix(const Matrix& m1)
{
	return Matrix(m1.mat.array().tanh().matrix());
}
inline Matrix SqrtMatrix(const Matrix& m1)
{
	return Matrix(m1.mat.array().sqrt().matrix());
}
inline Matrix AbsMatrix(const Matrix& m1)
{
	return Matrix(m1.mat.array().abs().matrix());
}

inline void SinMatrix(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.array().sin().matrix();
}
inline void CosMatrix(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.array().cos().matrix();
}
inline void TanMatrix(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.array().tan().matrix();
}
inline void TanhMatrix(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.array().tanh().matrix();
}
inline void SqrtMatrix(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.array().sqrt().matrix();
}
inline void AbsMatrix(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.array().abs().matrix();
}

inline Matrix Vector2Matrix(const Vector& vect)
{
	const auto& v = vect.getVector();
	return Matrix(v, static_cast<int>(v.size()), 1);
}

inline void Vector2Matrix(const Vector& vect, Matrix& out)
{
	const auto& v = vect.getVector();
	out = Matrix(v, static_cast<int>(v.size()), 1);
}

inline Matrix Transpose(const Matrix& m1)
{
	return Matrix(RowMajorMatrix(m1.mat.transpose()));
}
inline void Transpose(const Matrix& m1, Matrix& out)
{
	out.mat = m1.mat.transpose();
}

inline Matrix HadamardProduct(const Matrix& m1, const Matrix& m2)
{
	if (m1.getRows() == 1 && m1.getColumns() == 1) return Matrix(m2.mat * m1.getAt(0, 0));
	if (m2.getRows() == 1 && m2.getColumns() == 1) return Matrix(m1.mat * m2.getAt(0, 0));
	if (m1.getRows() == m2.getRows() && m1.getColumns() == 1) return Matrix(m2.mat.array().colwise() * m1.mat.col(0).array());
	if (m1.getRows() == m2.getRows() && m2.getColumns() == 1) return Matrix(m1.mat.array().colwise() * m2.mat.col(0).array());
	return Matrix(m1.mat.cwiseProduct(m2.mat));
}

inline void HadamardProduct(const Matrix& m1, const Matrix& m2, Matrix& out)
{
	if (m1.getRows() == 1 && m1.getColumns() == 1) out.mat = m2.mat * m1.getAt(0, 0);
	else if (m2.getRows() == 1 && m2.getColumns() == 1) out.mat = m1.mat * m2.getAt(0, 0);
	else if (m1.getRows() == m2.getRows() && m1.getColumns() == 1) out.mat = m2.mat.array().colwise() * m1.mat.col(0).array();
    else if (m1.getRows() == m2.getRows() && m2.getColumns() == 1) out.mat = m1.mat.array().colwise() * m2.mat.col(0).array();
	else out.mat = m1.mat.cwiseProduct(m2.mat);
}

inline std::vector<Vector> GenerateRandomVector(int vectors, int components, double min, double max)
{
	std::vector<Vector> output(vectors);
	std::vector<double> newVect(components);

	std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dis(min, max);

	for (int j = 0; j < output.size(); j++)
	{
		for (int i = 0; i < newVect.size(); i++)
		{
			newVect[i] = dis(gen);
		}
		output[j] = Vector(newVect);
	}
	
	return output;
}
inline Matrix GenerateRandomMatrix(int rows, int cols, double min, double max)
{

	std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dis(min, max);

	std::vector<double> outMat(rows * cols);
	for (int j = 0; j < rows * cols; j++)
	{
		outMat[j] = dis(gen);
	}
	
	return Matrix(std::move(outMat), rows, cols);
}

struct BoundaryBatch {
    Matrix inputs;
    Matrix targets;
    int derivativeOrder = 0;
	int functionIndex = -1;
	int derivativeAxis = -1;
};

