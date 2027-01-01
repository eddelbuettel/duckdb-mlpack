
#pragma once

#include <duckdb.hpp>
#include <mlpack.hpp>
#include <duckdb_utilities.hpp>
#include <mlpack_model_data.hpp>

namespace duckdb {

void MlpackLARSTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

void MlpackLARSPredictTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);

// Binding variants
void MlpackBindingLarsTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);
void MlpackBindingLarsPredictTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output);


} // namespace duckdb
