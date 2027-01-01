
#pragma once

#include <duckdb.hpp>
#include <mlpack.hpp>
#include <duckdb_utilities.hpp>
#include <mlpack_model_data.hpp>

namespace duckdb {

void MlpackSoftmaxRegressionTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

void MlpackSoftmaxRegressionPredictTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

// Binding variants
void MlpackBindingSoftmaxRegressionTrainTableFunction(ClientContext &context, TableFunctionInput &data_p,
													  DataChunk &output);
void MlpackBindingSoftmaxRegressionClassifyTableFunction(ClientContext &context, TableFunctionInput &data_p,
														 DataChunk &output);
void MlpackBindingSoftmaxRegressionProbabilitiesTableFunction(ClientContext &context, TableFunctionInput &data_p,
															  DataChunk &output);

} // namespace duckdb
