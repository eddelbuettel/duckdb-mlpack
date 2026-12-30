
#pragma once

#include <duckdb.hpp>
#include <mlpack.hpp>
#include <duckdb_utilities.hpp>
#include <mlpack_model_data.hpp>

namespace duckdb {

void MlpackLogisticRegressionTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

void MlpackLogisticRegressionPredictTableFunction(ClientContext &context, TableFunctionInput &data_p,
                                                  DataChunk &output);

// Binding variants
void MlpackBindingLogisticRegressionTrainTableFunction(ClientContext &context, TableFunctionInput &data_p,
													   DataChunk &output);
void MlpackBindingLogisticRegressionClassifyTableFunction(ClientContext &context, TableFunctionInput &data_p,
														  DataChunk &output);
void MlpackBindingLogisticRegressionProbabilitiesTableFunction(ClientContext &context, TableFunctionInput &data_p,
															   DataChunk &output);

} // namespace duckdb
