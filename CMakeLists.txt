cmake_minimum_required(VERSION 3.15)
project(NppAIPlugin VERSION 0.3.0 LANGUAGES CXX)

option(NPPAI_TEST_HOST_SEAM "Expose model-free plugin host initialization for integration tests" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)
enable_testing()

if (NOT CMAKE_GENERATOR_PLATFORM)
    set(CMAKE_GENERATOR_PLATFORM x64)
endif()

find_package(OpenMP)

add_library(NppAI SHARED
    src/NppAI_Core.cpp
    src/NppAI_Core.rc
    src/PluginDefinition.cpp
    src/GenerationContext.cpp
    src/GenerationStreamRouter.cpp
    src/GenerationTracking.cpp
    src/PluginPromptActions.cpp
    src/AutomaticModelRouting.cpp
    src/RemoteModelClient.cpp
    src/ValidatedGeneration.cpp
    src/PythonValidationProcess.cpp
    src/AIManager.cpp
    src/AIPromptPipeline.cpp
    src/RAGManager.cpp
    src/RepositoryIndexer.cpp
    src/RepositoryContext.cpp
    src/WorkspaceFileReader.cpp
    src/StructuredPatch.cpp
    src/PatchReview.cpp
    src/PatchRollback.cpp
    src/AgentFeedbackLoop.cpp
    src/BoundedRepairLoop.cpp
    src/AgentTaskOutcome.cpp
    src/TelemetryManager.cpp
    src/TelemetryRedaction.cpp
    src/NppAIEngine.cpp
)

add_custom_command(TARGET NppAI PRE_BUILD COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/increment_version.cmake COMMENT "Incrementing plugin version...")

target_include_directories(NppAI PRIVATE src src/DockingFeature)
target_link_libraries(NppAI PRIVATE user32 gdi32 shlwapi d3d11 d3dcompiler winhttp)

if(OpenMP_CXX_FOUND)
    target_link_libraries(NppAI PRIVATE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    target_compile_options(NppAI PRIVATE /EHsc /W3 /WX- /utf-8)
    target_link_options(NppAI PRIVATE /OPT:REF /OPT:ICF)
    if (CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64")
        target_compile_options(NppAI PRIVATE /O2)
        target_link_options(NppAI PRIVATE /MACHINE:ARM64)
    elseif (CMAKE_GENERATOR_PLATFORM STREQUAL "Win32")
        target_compile_options(NppAI PRIVATE /O2)
        target_link_options(NppAI PRIVATE /MACHINE:X86)
    else()
        # Keep the binary on the x64 baseline ISA. AVX2/FMA intrinsics are
        # selected at runtime only after CPUID + OSXSAVE/XCR0 checks.
        target_compile_options(NppAI PRIVATE /O2)
        target_link_options(NppAI PRIVATE /MACHINE:X64)
    endif()
    target_compile_definitions(NppAI PRIVATE UNICODE _UNICODE)
    if(NPPAI_TEST_HOST_SEAM)
        target_compile_definitions(NppAI PRIVATE NPPAI_TESTING)
    endif()
endif()

function(add_nppai_test target source)
    add_executable(${target} ${source} src/NppAIEngine.cpp)
    target_include_directories(${target} PRIVATE src)
    target_compile_definitions(${target} PRIVATE NPPAI_TESTING)
    target_link_libraries(${target} PRIVATE d3d11 d3dcompiler)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
    endif()
endfunction()

add_nppai_test(TestEngine test_engine.cpp)
add_nppai_test(StagedNativeRunner tests/native_staged_runner.cpp)
add_nppai_test(DumpNativeLogits tests/dump_native_logits.cpp)
add_nppai_test(TestTensor tests/test_tensor.cpp)
add_nppai_test(TestModelLoader tests/test_model_loader.cpp)
add_nppai_test(TestMoERouter tests/test_moe_router.cpp)
add_nppai_test(TestMoEInference tests/test_moe_inference.cpp)
add_nppai_test(TestTokenizer tests/test_tokenizer.cpp)
add_nppai_test(TestGenerationPipeline tests/test_generation_pipeline.cpp)
add_executable(TestAIPromptPipeline tests/test_ai_prompt_pipeline.cpp src/AIPromptPipeline.cpp)
target_include_directories(TestAIPromptPipeline PRIVATE src)
add_executable(TestPluginPromptActions tests/test_plugin_prompt_actions.cpp src/PluginPromptActions.cpp)
target_include_directories(TestPluginPromptActions PRIVATE src)
add_executable(TestGenerationContext tests/test_generation_context.cpp src/GenerationContext.cpp)
target_include_directories(TestGenerationContext PRIVATE src)
add_executable(TestPluginGenerationFlow
    tests/test_plugin_generation_flow.cpp
    src/PluginPromptActions.cpp
    src/GenerationContext.cpp
    src/GenerationStreamRouter.cpp
    src/AIPromptPipeline.cpp
)
target_include_directories(TestPluginGenerationFlow PRIVATE src)
add_executable(TestGenerationStreamRouter tests/test_generation_stream_router.cpp src/GenerationStreamRouter.cpp)
target_include_directories(TestGenerationStreamRouter PRIVATE src)
add_executable(TestGenerationTracking tests/test_generation_tracking.cpp src/GenerationTracking.cpp)
target_include_directories(TestGenerationTracking PRIVATE src)
add_executable(TestTelemetryRedaction tests/test_telemetry_redaction.cpp src/TelemetryRedaction.cpp)
target_include_directories(TestTelemetryRedaction PRIVATE src)
add_executable(TestRAGRetrieval tests/test_rag_retrieval.cpp src/RAGManager.cpp src/RepositoryIndexer.cpp)
target_include_directories(TestRAGRetrieval PRIVATE src)
target_compile_definitions(TestRAGRetrieval PRIVATE NPPAI_TESTING)
add_executable(TestRAGRetrievalQuality tests/test_rag_retrieval_quality.cpp src/RAGManager.cpp src/RepositoryIndexer.cpp)
add_executable(RagRepositoryPredictions tests/rag_repository_predictions.cpp src/RAGManager.cpp src/RepositoryIndexer.cpp)
target_include_directories(RagRepositoryPredictions PRIVATE src)
target_compile_definitions(RagRepositoryPredictions PRIVATE NPPAI_TESTING)
target_include_directories(TestRAGRetrievalQuality PRIVATE src)
target_compile_definitions(TestRAGRetrievalQuality PRIVATE NPPAI_TESTING)
add_executable(TestRepositoryContext tests/test_repository_context.cpp src/RepositoryContext.cpp)
target_include_directories(TestRepositoryContext PRIVATE src)
add_executable(TestWorkspaceFileReader tests/test_workspace_file_reader.cpp src/WorkspaceFileReader.cpp)
target_include_directories(TestWorkspaceFileReader PRIVATE src)
add_executable(TestStructuredPatch tests/test_structured_patch.cpp src/StructuredPatch.cpp)
target_include_directories(TestStructuredPatch PRIVATE src)
add_executable(TestPatchReview tests/test_patch_review.cpp src/PatchReview.cpp src/StructuredPatch.cpp src/WorkspaceFileReader.cpp)
target_include_directories(TestPatchReview PRIVATE src)
add_executable(TestPatchRollback tests/test_patch_rollback.cpp src/PatchRollback.cpp src/PatchReview.cpp src/StructuredPatch.cpp src/WorkspaceFileReader.cpp)
target_include_directories(TestPatchRollback PRIVATE src)
add_executable(TestAgentFeedbackLoop tests/test_agent_feedback_loop.cpp src/AgentFeedbackLoop.cpp src/GenerationStreamRouter.cpp)
target_include_directories(TestAgentFeedbackLoop PRIVATE src)
add_executable(TestBoundedRepairLoop tests/test_bounded_repair_loop.cpp src/BoundedRepairLoop.cpp src/AgentFeedbackLoop.cpp src/GenerationStreamRouter.cpp)
target_include_directories(TestBoundedRepairLoop PRIVATE src)
add_executable(TestAgentTaskOutcome tests/test_agent_task_outcome.cpp src/AgentTaskOutcome.cpp src/BoundedRepairLoop.cpp src/AgentFeedbackLoop.cpp src/GenerationStreamRouter.cpp src/StructuredPatch.cpp)
target_include_directories(TestAgentTaskOutcome PRIVATE src)
add_executable(TestAgentWorkflowIntegration tests/test_agent_workflow_integration.cpp src/AgentFeedbackLoop.cpp src/GenerationStreamRouter.cpp src/PatchReview.cpp src/PatchRollback.cpp src/StructuredPatch.cpp src/WorkspaceFileReader.cpp)
target_include_directories(TestAgentWorkflowIntegration PRIVATE src)
add_executable(TestRepositoryTaskEvaluator tests/test_repository_task_evaluator.cpp src/RepositoryTaskEvaluator.cpp)
target_include_directories(TestRepositoryTaskEvaluator PRIVATE src)
add_executable(TestPluginDllContract tests/test_plugin_dll_contract.cpp)
add_dependencies(TestPluginDllContract NppAI)
add_executable(TestPluginHostLifecycle tests/test_plugin_host_lifecycle.cpp)
target_include_directories(TestPluginHostLifecycle PRIVATE src)
add_dependencies(TestPluginHostLifecycle NppAI)
if(MSVC)
    # The DLL contract compares localized command names containing Polish
    # characters. Compile the test source as UTF-8 so its expected wide
    # string literals match the UTF-8-compiled plugin.
    target_compile_options(TestPluginDllContract PRIVATE /utf-8)
    target_compile_options(TestPluginHostLifecycle PRIVATE /utf-8)
endif()

add_test(NAME TensorMath COMMAND TestTensor)
add_test(NAME ModelLoaderValidation COMMAND TestModelLoader)
add_test(NAME MoETopKRouting COMMAND TestMoERouter)
add_test(NAME MoEInferenceCorrectness COMMAND TestMoEInference)
add_test(NAME TokenizerFallback COMMAND TestTokenizer)
add_test(NAME GenerationPipeline COMMAND TestGenerationPipeline)
add_test(NAME AIPromptPipeline COMMAND TestAIPromptPipeline)
add_test(NAME PluginPromptActions COMMAND TestPluginPromptActions)
add_test(NAME GenerationContext COMMAND TestGenerationContext)
add_test(NAME PluginGenerationFlow COMMAND TestPluginGenerationFlow)
add_test(NAME GenerationStreamRouter COMMAND TestGenerationStreamRouter)
add_test(NAME GenerationTracking COMMAND TestGenerationTracking)
add_test(NAME TelemetryRedaction COMMAND TestTelemetryRedaction)
add_test(NAME RAGRetrieval COMMAND TestRAGRetrieval)
add_test(NAME RAGRetrievalQuality COMMAND TestRAGRetrievalQuality)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME RAGRepositoryEndToEnd
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rag_repository_e2e.py $<TARGET_FILE:RagRepositoryPredictions>)
    set_tests_properties(RAGRepositoryEndToEnd PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} LABELS "integration;rag" TIMEOUT 45)
endif()
add_test(NAME RepositoryContext COMMAND TestRepositoryContext)
add_test(NAME WorkspaceFileReader COMMAND TestWorkspaceFileReader)
add_test(NAME StructuredPatch COMMAND TestStructuredPatch)
add_test(NAME PatchReview COMMAND TestPatchReview)
add_test(NAME PatchRollback COMMAND TestPatchRollback)
add_test(NAME AgentFeedbackLoop COMMAND TestAgentFeedbackLoop)
add_test(NAME BoundedRepairLoop COMMAND TestBoundedRepairLoop)
add_test(NAME AgentTaskOutcome COMMAND TestAgentTaskOutcome)
add_test(NAME AgentWorkflowIntegration COMMAND TestAgentWorkflowIntegration)
add_test(NAME RepositoryTaskEvaluator COMMAND TestRepositoryTaskEvaluator)
add_test(NAME PluginDllContract COMMAND TestPluginDllContract $<TARGET_FILE:NppAI>)
add_test(NAME PluginHostLifecycle COMMAND TestPluginHostLifecycle $<TARGET_FILE:NppAI>)

set_tests_properties(TensorMath PROPERTIES LABELS "unit" TIMEOUT 30)
set_tests_properties(ModelLoaderValidation PROPERTIES LABELS "unit;security" TIMEOUT 30)
set_tests_properties(MoETopKRouting PROPERTIES LABELS "unit;moe" TIMEOUT 30)
set_tests_properties(MoEInferenceCorrectness PROPERTIES LABELS "unit;integration;moe" TIMEOUT 30)
set_tests_properties(TokenizerFallback PROPERTIES LABELS "unit" TIMEOUT 30)
set_tests_properties(GenerationPipeline PROPERTIES LABELS "integration" TIMEOUT 30)
set_tests_properties(AIPromptPipeline PROPERTIES LABELS "unit;integration" TIMEOUT 30)
set_tests_properties(PluginPromptActions PROPERTIES LABELS "unit;integration;plugin" TIMEOUT 30)
set_tests_properties(GenerationContext PROPERTIES LABELS "unit;integration;rag" TIMEOUT 30)
set_tests_properties(PluginGenerationFlow PROPERTIES LABELS "integration;plugin;rag" TIMEOUT 30)
set_tests_properties(GenerationStreamRouter PROPERTIES LABELS "unit;integration;plugin" TIMEOUT 30)
set_tests_properties(GenerationTracking PROPERTIES LABELS "unit;integration;plugin" TIMEOUT 30)
set_tests_properties(TelemetryRedaction PROPERTIES LABELS "unit;security;telemetry" TIMEOUT 30)
set_tests_properties(RAGRetrieval PROPERTIES LABELS "unit;rag" TIMEOUT 30)
set_tests_properties(RAGRetrievalQuality PROPERTIES LABELS "integration;rag;quality" TIMEOUT 30)
set_tests_properties(RepositoryContext PROPERTIES LABELS "unit;integration;rag" TIMEOUT 30)
set_tests_properties(WorkspaceFileReader PROPERTIES LABELS "unit;integration;security;agent" TIMEOUT 30)
set_tests_properties(StructuredPatch PROPERTIES LABELS "unit;integration;agent" TIMEOUT 30)
set_tests_properties(PatchReview PROPERTIES LABELS "unit;integration;security;agent" TIMEOUT 30)
set_tests_properties(PatchRollback PROPERTIES LABELS "unit;integration;security;agent;recovery" TIMEOUT 30)
set_tests_properties(AgentFeedbackLoop PROPERTIES LABELS "unit;integration;agent" TIMEOUT 30)
set_tests_properties(BoundedRepairLoop PROPERTIES LABELS "unit;integration;agent;safety" TIMEOUT 30)
set_tests_properties(AgentTaskOutcome PROPERTIES LABELS "unit;integration;agent;training" TIMEOUT 30)
set_tests_properties(AgentWorkflowIntegration PROPERTIES LABELS "integration;agent;recovery" TIMEOUT 30)
set_tests_properties(RepositoryTaskEvaluator PROPERTIES LABELS "unit;integration;agent;evaluation" TIMEOUT 30)
set_tests_properties(PluginDllContract PROPERTIES LABELS "integration;plugin" TIMEOUT 30)
set_tests_properties(PluginHostLifecycle PROPERTIES LABELS "integration;plugin;host" TIMEOUT 30)

option(NPPAI_BUILD_BENCHMARKS "Build NppAI microbenchmarks" OFF)

if(NPPAI_BUILD_BENCHMARKS)
    add_executable(BenchmarkRAGRanking benchmarks/benchmark_rag_ranking.cpp src/RAGManager.cpp)
    target_include_directories(BenchmarkRAGRanking PRIVATE src)
    add_executable(BenchmarkRAGRetrieval benchmarks/benchmark_rag_retrieval.cpp src/RAGManager.cpp src/RepositoryIndexer.cpp)
    target_include_directories(BenchmarkRAGRetrieval PRIVATE src)
    add_executable(BenchmarkRAGIndex benchmarks/benchmark_rag_index.cpp src/RAGManager.cpp src/RepositoryIndexer.cpp)
    target_include_directories(BenchmarkRAGIndex PRIVATE src)
    if(WIN32)
        target_link_libraries(BenchmarkRAGIndex PRIVATE psapi)
    endif()
    add_executable(BenchmarkTensor benchmarks/benchmark_tensor.cpp src/NppAIEngine.cpp)
    target_include_directories(BenchmarkTensor PRIVATE src)
    target_compile_definitions(BenchmarkTensor PRIVATE NPPAI_TESTING)
    target_link_libraries(BenchmarkTensor PRIVATE d3d11 d3dcompiler)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(BenchmarkTensor PRIVATE OpenMP::OpenMP_CXX)
    endif()

    add_executable(BenchmarkMoE benchmarks/benchmark_moe.cpp src/NppAIEngine.cpp)
    target_include_directories(BenchmarkMoE PRIVATE src)
    target_compile_definitions(BenchmarkMoE PRIVATE NPPAI_TESTING)
    target_link_libraries(BenchmarkMoE PRIVATE d3d11 d3dcompiler)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(BenchmarkMoE PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

add_executable(TestAutomaticModelRouting tests/test_automatic_model_routing.cpp src/AutomaticModelRouting.cpp src/RemoteModelClient.cpp)
target_include_directories(TestAutomaticModelRouting PRIVATE src)
target_link_libraries(TestAutomaticModelRouting PRIVATE winhttp)
add_test(NAME TestAutomaticModelRouting COMMAND TestAutomaticModelRouting)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND AND NPPAI_TEST_HOST_SEAM)
    add_test(NAME TestPluginRemoteTransport COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_plugin_remote_transport.py $<TARGET_FILE:TestAutomaticModelRouting> $<TARGET_FILE:NppAI>)
    set_tests_properties(TestPluginRemoteTransport PROPERTIES TIMEOUT 120)
endif()

add_custom_command(TARGET NppAI POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/sandbox_validate.py $<TARGET_FILE_DIR:NppAI>/sandbox_validate.py)
add_executable(TestValidatedGeneration tests/test_validated_generation.cpp src/ValidatedGeneration.cpp src/AgentFeedbackLoop.cpp src/BoundedRepairLoop.cpp src/GenerationStreamRouter.cpp src/StructuredPatch.cpp src/AgentTaskOutcome.cpp src/PatchReview.cpp src/WorkspaceFileReader.cpp)
target_include_directories(TestValidatedGeneration PRIVATE src)
add_test(NAME ValidatedGeneration COMMAND TestValidatedGeneration)
add_executable(TestPythonValidationProcess tests/test_python_validation_process.cpp src/PythonValidationProcess.cpp)
target_include_directories(TestPythonValidationProcess PRIVATE src)
if(Python3_Interpreter_FOUND)
    add_test(NAME PythonValidationProcess COMMAND TestPythonValidationProcess ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixture_validator_process.py)
    set_tests_properties(PythonValidationProcess PROPERTIES TIMEOUT 30)
endif()

add_custom_command(TARGET NppAI POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/program_validate.py $<TARGET_FILE_DIR:NppAI>/program_validate.py)
add_custom_command(TARGET NppAI POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_CURRENT_SOURCE_DIR}/validation $<TARGET_FILE_DIR:NppAI>/validation)
