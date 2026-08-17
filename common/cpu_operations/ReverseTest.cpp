/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <numeric>
#include <string>
#include <vector>

#include "NeuralNetworksWrapper.h"
#include "Reverse.h"

namespace android {
namespace nn {
namespace wrapper {

using ::testing::ElementsAreArray;
using ::testing::TestWithParam;
using ::testing::ValuesIn;

// Reusable template for driving a Reverse operation execution end-to-end.
template <typename T>
void RunReverseTest(Type type, const std::vector<uint32_t>& inputShape, int32_t axis,
                    const std::vector<T>& input, const std::vector<T>& expected, float scale = 0.0f,
                    int32_t zeroPoint = 0) {
    std::vector<uint32_t> inputs;
    Model model;

    OperandType inputType(type, inputShape, scale, zeroPoint);
    inputs.push_back(model.addOperand(&inputType));

    OperandType axisType(Type::TENSOR_INT32, {1});
    inputs.push_back(model.addOperand(&axisType));

    std::vector<uint32_t> outputs;
    OperandType outputType(type, inputShape, scale, zeroPoint);
    outputs.push_back(model.addOperand(&outputType));

    model.addOperation(ANEURALNETWORKS_REVERSE, inputs, outputs);
    model.identifyInputsAndOutputs(inputs, outputs);
    model.finish();

    ASSERT_TRUE(model.isValid());

    Compilation compilation(&model);
    compilation.finish();
    Execution execution(&compilation);

    std::vector<T> output(input.size());

    ASSERT_EQ(execution.setInput(reverse_op::kInputTensor, input.data(), sizeof(T) * input.size()),
              Result::NO_ERROR);
    ASSERT_EQ(execution.setInput(reverse_op::kInputAxisTensor, &axis, sizeof(int32_t)),
              Result::NO_ERROR);
    ASSERT_EQ(execution.setOutput(reverse_op::kOutputTensor, output.data(),
                                  sizeof(T) * output.size()),
              Result::NO_ERROR);

    ASSERT_EQ(execution.compute(), Result::NO_ERROR);
    EXPECT_THAT(output, ElementsAreArray(expected));
}

// --- 1. Parameterized Structural and Axis Traversal Tests ---
struct ReverseAxesTestCase {
    std::string test_name;
    std::vector<uint32_t> shape;
    int32_t axis;
    std::vector<float> input;
    std::vector<float> expected;
};

class ReverseAxesTest : public TestWithParam<ReverseAxesTestCase> {};

TEST_P(ReverseAxesTest, CorrectReversalAcrossDimensionsAndAxes) {
    const auto& test_case = GetParam();
    RunReverseTest<float>(Type::TENSOR_FLOAT32, test_case.shape, test_case.axis, test_case.input,
                          test_case.expected);
}

INSTANTIATE_TEST_SUITE_P(
        ReverseAxesTests, ReverseAxesTest,
        ValuesIn<ReverseAxesTestCase>({
                // Simple 1D Test
                {"Simple1D_Axis0", {3}, 0, {6.0f, 7.0f, 8.0f}, {8.0f, 7.0f, 6.0f}},

                // 3D Tensor [2, 3, 4] reversing across Axes 0, 1, and 2
                {"Dim3_Axis0",
                 {2, 3, 4},
                 0,
                 /*input=*/
                 {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                  12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23},
                 /*expected=*/
                 {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                  0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11}},
                {"Dim3_Axis1",
                 {2, 3, 4},
                 1,
                 /*input=*/
                 {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                  12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23},
                 /*expected=*/
                 {8,  9,  10, 11, 4,  5,  6,  7,  0,  1,  2,  3,
                  20, 21, 22, 23, 16, 17, 18, 19, 12, 13, 14, 15}},
                {"Dim3_Axis2",
                 {2, 3, 4},
                 2,
                 /*input=*/
                 {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                  12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23},
                 /*expected=*/
                 {3,  2,  1,  0,  7,  6,  5,  4,  11, 10, 9,  8,
                  15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20}},

                // 4D Tensor [2, 2, 2, 2] reversing across Axes 0, 1, 2, and 3
                {"Dim4_Axis0",
                 {2, 2, 2, 2},
                 0,
                 /*input=*/
                 {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                 /*expected=*/
                 {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7}},
                {"Dim4_Axis1",
                 {2, 2, 2, 2},
                 1,
                 /*input=*/
                 {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                 /*expected=*/
                 {4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11}},
                {"Dim4_Axis2",
                 {2, 2, 2, 2},
                 2,
                 /*input=*/
                 {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                 /*expected=*/
                 {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13}},
                {"Dim4_Axis3",
                 {2, 2, 2, 2},
                 3,
                 /*input=*/
                 {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                 /*expected=*/
                 {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14}},

                // 8D Tensor (NNAPI/TFLite maximum rank 8, reversing innermost axis)
                {"Dim8_MaxRank",
                 {1, 1, 1, 1, 1, 1, 2, 3},
                 7,
                 {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                 {3.0f, 2.0f, 1.0f, 6.0f, 5.0f, 4.0f}},
        }),
        [](const ::testing::TestParamInfo<ReverseAxesTest::ParamType>& info) {
            return info.param.test_name;
        });

// --- 2. Type & Quantization Tests ---
TEST(ReverseOpTest, Float16) {
    RunReverseTest<_Float16>(Type::TENSOR_FLOAT16, {2, 3}, 1,
                             {_Float16(1.0f), _Float16(2.0f), _Float16(3.0f), _Float16(4.0f),
                              _Float16(5.0f), _Float16(6.0f)},
                             {_Float16(3.0f), _Float16(2.0f), _Float16(1.0f), _Float16(6.0f),
                              _Float16(5.0f), _Float16(4.0f)});
}

TEST(ReverseOpTest, Int32) {
    RunReverseTest<int32_t>(Type::TENSOR_INT32, {2, 3}, 0, {10, 20, 30, 40, 50, 60},
                            {40, 50, 60, 10, 20, 30});
}

TEST(ReverseOpTest, Quant8Asymm) {
    RunReverseTest<uint8_t>(Type::TENSOR_QUANT8_ASYMM, {2, 3}, 1, {1, 2, 3, 4, 5, 6},
                            {3, 2, 1, 6, 5, 4}, /*scale=*/0.5f, /*zeroPoint=*/4);
}

TEST(ReverseOpTest, Quant8AsymmSigned) {
    RunReverseTest<int8_t>(Type::TENSOR_QUANT8_ASYMM_SIGNED, {2, 3}, 1, {-5, 0, 5, -10, 10, 20},
                           {5, 0, -5, 20, 10, -10}, /*scale=*/0.25f, /*zeroPoint=*/-9);
}

}  // namespace wrapper
}  // namespace nn
}  // namespace android
