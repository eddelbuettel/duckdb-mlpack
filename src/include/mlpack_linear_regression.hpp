
#pragma once

#include <duckdb.hpp>
#include <mlpack.hpp>
#include <duckdb_utilities.hpp>
#include <mlpack_model_data.hpp>

namespace duckdb {

void MlpackLinearRegressionTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

void MlpackLinearRegressionPredictTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

// Binding variants
void MlpackBindingLinearRegressionTrainTableFunction(ClientContext &context, TableFunctionInput &data_p,
													 DataChunk &output);
void MlpackBindingLinearRegressionPredictTableFunction(ClientContext &context, TableFunctionInput &data_p,
													   DataChunk &output);


} // namespace duckdb
