//============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
//============================================================================

#include <opencv2/core.hpp>
using namespace cv;
#include <jni.h>
#include <string>
#include <iostream>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>

#include "hpp/inference.h"
#include "hpp/Util.hpp"

#include "zdl/SNPE/SNPE.hpp"
#include "zdl/SNPE/SNPEFactory.hpp"

extern "C" JNIEXPORT jstring JNICALL
Java_com_qc_posedetectionYoloNAS_SNPEHelper_queryRuntimes(
        JNIEnv* env,
        jobject /* this */,
        jstring native_dir_path) {
    const char *cstr = env->GetStringUTFChars(native_dir_path, nullptr);
    env->ReleaseStringUTFChars(native_dir_path, cstr);

    std::string runT_Status;
    std::string nativeLibPath = std::string(cstr);

//    runT_Status += "\nLibs Path : " + nativeLibPath + "\n";

    if (!SetAdspLibraryPath(nativeLibPath)) {
        __android_log_print(ANDROID_LOG_INFO, "SNPE ", "Failed to set ADSP Library Path\n");

        runT_Status += "\nFailed to set ADSP Library Path\nTerminating";
        return env->NewStringUTF(runT_Status.c_str());
    }

    // ====================================================================================== //
    runT_Status = "Querying Runtimes : \n\n";
    // DSP unsignedPD check
    if (!zdl::SNPE::SNPEFactory::isRuntimeAvailable(zdl::DlSystem::Runtime_t::DSP,zdl::DlSystem::RuntimeCheckOption_t::UNSIGNEDPD_CHECK)) {
        __android_log_print(ANDROID_LOG_INFO, "SNPE ", "UnsignedPD DSP runtime : Absent\n");
        runT_Status += "UnsignedPD DSP runtime : Absent\n";
    }
    else {
        __android_log_print(ANDROID_LOG_INFO, "SNPE ", "UnsignedPD DSP runtime : Present\n");
        runT_Status += "UnsignedPD DSP runtime : Present\n";
    }
    // DSP signedPD check
    if (!zdl::SNPE::SNPEFactory::isRuntimeAvailable(zdl::DlSystem::Runtime_t::DSP)) {
        __android_log_print(ANDROID_LOG_INFO, "SNPE ", "DSP runtime : Absent\n");
        runT_Status += "DSP runtime : Absent\n";
    }
    else {
        __android_log_print(ANDROID_LOG_INFO, "SNPE ", "DSP runtime : Present\n");
        runT_Status += "DSP runtime : Present\n";
    }
    // GPU check
    if (!zdl::SNPE::SNPEFactory::isRuntimeAvailable(zdl::DlSystem::Runtime_t::GPU)) {
        __android_log_print(ANDROID_LOG_INFO, "SNPE ", "GPU runtime : Absent\n");
        runT_Status += "GPU runtime : Absent\n";
    }
    else {
        __android_log_print(ANDROID_LOG_INFO, "SNPE ", "GPU runtime : Present\n");
        runT_Status += "GPU runtime : Present\n";
    }
    // CPU check
    if (!zdl::SNPE::SNPEFactory::isRuntimeAvailable(zdl::DlSystem::Runtime_t::CPU)) {
        __android_log_print(ANDROID_LOG_INFO, "SNPE ", "CPU runtime : Absent\n");
        runT_Status += "CPU runtime : Absent\n";
    }
    else {
        __android_log_print(ANDROID_LOG_INFO, "SNPE ", "CPU runtime : Present\n");
        runT_Status += "CPU runtime : Present\n";
    }

    return env->NewStringUTF(runT_Status.c_str());
}



//initializing network
extern "C"
JNIEXPORT jstring JNICALL
Java_com_qc_posedetectionYoloNAS_SNPEHelper_initSNPE(JNIEnv *env, jobject thiz, jobject asset_manager, jchar runtime) {
    LOGI("Reading SNPE DLC ...");
    std::string result;

    AAssetManager* mgr = AAssetManager_fromJava(env, asset_manager);
    AAsset* asset_BB = AAssetManager_open(mgr, "Quant_yoloNas_s_320.dlc", AASSET_MODE_UNKNOWN);
    if (NULL == asset_BB) {
        LOGE("Failed to load ASSET, needed to load DLC\n");
        result = "Failed to load ASSET, needed to load DLC\n";
        return env->NewStringUTF(result.c_str());
    }

    long dlc_size_BB = AAsset_getLength(asset_BB);
    LOGI("DLC BB Size = %ld MB\n", dlc_size_BB / (1024*1024));
    result += "DLC BB Size = " + std::to_string(dlc_size_BB);
    char* dlc_buffer_BB = (char*) malloc(sizeof(char) * dlc_size_BB);
    AAsset_read(asset_BB, dlc_buffer_BB, dlc_size_BB);

    result += "\n\nBuilding Models DLC Network:\n";
    result += build_network_BB(reinterpret_cast<const uint8_t *>(dlc_buffer_BB), dlc_size_BB,runtime);

    AAsset* asset_HRNET = AAssetManager_open(mgr, "hrnet_axis_int8.dlc", AASSET_MODE_UNKNOWN);
    if (NULL == asset_HRNET) {
        LOGE("Failed to load ASSET, needed to load DLC\n");
        result = "Failed to load ASSET, needed to load DLC\n";
        return env->NewStringUTF(result.c_str());
    }

    long dlc_size_HRNET = AAsset_getLength(asset_HRNET);
    LOGI("DLC HRNET Size = %ld MB\n", dlc_size_HRNET / (1024*1024));
    result += "DLC HRNET Size = " + std::to_string(dlc_size_HRNET);
    char* dlc_buffer_HRNET = (char*) malloc(sizeof(char) * dlc_size_HRNET);
    AAsset_read(asset_HRNET, dlc_buffer_HRNET, dlc_size_HRNET);
    result += build_network_pose(reinterpret_cast<const uint8_t *>(dlc_buffer_HRNET), dlc_size_HRNET,runtime);

    // Load exercise classifier DLC (optional — app still works if absent)
    AAsset* asset_classifier = AAssetManager_open(mgr, "exercise_classifier.dlc", AASSET_MODE_UNKNOWN);
    if (asset_classifier != NULL) {
        long dlc_size_classifier = AAsset_getLength(asset_classifier);
        LOGI("DLC Classifier Size = %ld bytes\n", dlc_size_classifier);
        result += "\nDLC Classifier Size = " + std::to_string(dlc_size_classifier);
        char* dlc_buffer_classifier = (char*) malloc(sizeof(char) * dlc_size_classifier);
        AAsset_read(asset_classifier, dlc_buffer_classifier, dlc_size_classifier);
        result += build_network_classifier(reinterpret_cast<const uint8_t *>(dlc_buffer_classifier), dlc_size_classifier, runtime);
        free(dlc_buffer_classifier);
        AAsset_close(asset_classifier);
    } else {
        LOGI("exercise_classifier.dlc not found — classifier disabled, defaulting to Rest");
        result += "\nexercise_classifier.dlc not found (classifier disabled)\n";
    }

    return env->NewStringUTF(result.c_str());
}


//inference
extern "C"
JNIEXPORT jint JNICALL
Java_com_qc_posedetectionYoloNAS_SNPEHelper_inferSNPE(JNIEnv *env, jobject thiz, jlong inputMat, jint actual_width, jint actual_height,
                                                     jobjectArray jposecoords, jobjectArray jboxcoords, jobjectArray objnames) {

    LOGI("infer SNPE S");


    cv::Mat &img = *(cv::Mat*) inputMat;
    std::string bs;
    int numberofhuman = 0; //TODO take from model
    std::vector<std::vector<float>> BB_coords;
    std::vector<BoxCornerEncoding> results;
    std::vector<std::string> BB_names;

    float*** multiperscoords = execcomb(img,actual_width, actual_height, numberofhuman, BB_coords);

    if(numberofhuman ==0){
        LOGI("No human detected");
    }

    else if(multiperscoords == nullptr){
        LOGE("fatal ERROR");
        return 0;
    }

    else {
        LOGI("number of detected human: %d",numberofhuman);

        //jposecoords is 3D array of size numofhuman x numJoints x 2(xcoord and ycoord)
        for (int z = 0; z < numberofhuman; z++){
            jobjectArray singleperson = (jobjectArray) env->GetObjectArrayElement(jposecoords, z);

            jfloatArray boxcoords = (jfloatArray) env->GetObjectArrayElement(jboxcoords, z);
            float tempbox[5]; //4 coords and 1 processing time
            for(int k=0;k<5;k++)
                tempbox[k]=BB_coords[z][k];
            env->SetFloatArrayRegion(boxcoords,0,5,tempbox);

            for (int i = 0; i < 17; i++) {
                float temp[2];
                temp[0] = multiperscoords[z][i][0];
                temp[1] = multiperscoords[z][i][1];
                jfloatArray oneDarray = (jfloatArray) env->GetObjectArrayElement(singleperson, i);
                env->SetFloatArrayRegion(oneDarray, 0, 2, temp);
            }
            env->SetObjectArrayElement(jposecoords,z,singleperson);
        }

        LOGI("execute_net_returned successfully");
    }
    LOGI("infer SNPE E");

    return numberofhuman;

}


// ============================================================
// Active exercise class, set from Kotlin when user selects
// an exercise. -1 means auto-detect via classifier.
// ============================================================
static int g_activeExerciseClass = -1; // -1 = auto

extern "C"
JNIEXPORT void JNICALL
Java_com_qc_posedetectionYoloNAS_SNPEHelper_setActiveExercise(JNIEnv* env, jobject thiz, jint exerciseClass) {
    g_activeExerciseClass = exerciseClass;
    LOGI("Active exercise set to %d", g_activeExerciseClass);
}

// ============================================================
// inferSNPEWithResult — same as inferSNPE but also fills a
// FrameResult and returns it to Kotlin layer.
//
// Returns: number of humans detected
// Fills:   jposecoords, jboxcoords, objnames  (existing format)
//          jframeResult float[6]:
//            [0] = exerciseClass (float cast)
//            [1] = jointAngle
//            [2] = formViolation (0.0 or 1.0)
//            [3] = violationType (float cast)
//            [4] = inferenceTimeNs (float cast, ms precision)
//            [5] = cpuFallbackTimeNs (0 — computed async)
// ============================================================
extern "C"
JNIEXPORT jint JNICALL
Java_com_qc_posedetectionYoloNAS_SNPEHelper_inferSNPEWithResult(
        JNIEnv *env, jobject thiz,
        jlong inputMat, jint actual_width, jint actual_height,
        jobjectArray jposecoords, jobjectArray jboxcoords, jobjectArray objnames,
        jfloatArray jframeResult) {

    LOGI("inferSNPEWithResult S");

    cv::Mat &img = *(cv::Mat*) inputMat;
    int numberofhuman = 0;
    std::vector<std::vector<float>> BB_coords;

    struct timeval t_npu_start, t_npu_end;
    gettimeofday(&t_npu_start, NULL);

    float*** multiperscoords = execcomb(img, actual_width, actual_height, numberofhuman, BB_coords);

    gettimeofday(&t_npu_end, NULL);
    long npuMs  = (long)((t_npu_end.tv_sec  - t_npu_start.tv_sec)  * 1000LL +
                         (t_npu_end.tv_usec - t_npu_start.tv_usec) / 1000LL);
    long npuNs  = npuMs * 1000000LL;

    FrameResult frameResult;
    frameResult.exerciseClass     = EXERCISE_REST;
    frameResult.jointAngle        = 0.0f;
    frameResult.formViolation     = false;
    frameResult.violationType     = VIOLATION_NONE;
    frameResult.inferenceTimeNs   = npuNs;
    frameResult.cpuFallbackTimeNs = 0;
    for (int i = 0; i < 34; i++) frameResult.keypoints[i] = 0.0f;

    if (numberofhuman == 0) {
        LOGI("inferSNPEWithResult: No human detected");
    } else if (multiperscoords == nullptr) {
        LOGE("inferSNPEWithResult: fatal ERROR");
        return 0;
    } else {
        LOGI("inferSNPEWithResult: %d humans detected", numberofhuman);

        // Marshal pose coords + box coords (same as inferSNPE)
        for (int z = 0; z < numberofhuman; z++) {
            jobjectArray singleperson = (jobjectArray) env->GetObjectArrayElement(jposecoords, z);
            jfloatArray boxcoords = (jfloatArray) env->GetObjectArrayElement(jboxcoords, z);
            float tempbox[5];
            for (int k = 0; k < 5; k++) tempbox[k] = BB_coords[z][k];
            env->SetFloatArrayRegion(boxcoords, 0, 5, tempbox);
            for (int i = 0; i < 17; i++) {
                float temp[2] = { multiperscoords[z][i][0], multiperscoords[z][i][1] };
                jfloatArray oneDarray = (jfloatArray) env->GetObjectArrayElement(singleperson, i);
                env->SetFloatArrayRegion(oneDarray, 0, 2, temp);
            }
            env->SetObjectArrayElement(jposecoords, z, singleperson);
        }

        // Build flat keypoints array from person 0 for angle computation and a
        // normalized copy for the exercise classifier input contract.
        float kp34[34] = {0.0f};
        float kp34Classifier[34] = {0.0f};
        const float invWidth = actual_width > 0 ? 1.0f / static_cast<float>(actual_width) : 1.0f;
        const float invHeight = actual_height > 0 ? 1.0f / static_cast<float>(actual_height) : 1.0f;
        for (int i = 0; i < 17; i++) {
            kp34[i * 2]     = multiperscoords[0][i][0];
            kp34[i * 2 + 1] = multiperscoords[0][i][1];
            kp34Classifier[i * 2]     = kp34[i * 2] * invWidth;
            kp34Classifier[i * 2 + 1] = kp34[i * 2 + 1] * invHeight;
        }

        // Determine exercise class
        int exerciseClass = g_activeExerciseClass;
        if (exerciseClass < 0) {
            // Auto-detect via classifier
            exerciseClass = runClassifier(kp34Classifier);
        }
        if (exerciseClass < EXERCISE_REST || exerciseClass > EXERCISE_JUMPING_JACKS) {
            exerciseClass = EXERCISE_REST;
        }

        // Compute angle + form violations
        frameResult = computeFrameResult(kp34, exerciseClass, npuNs, 0L);
    }

    // Write FrameResult back to Java float[6]
    if (jframeResult != nullptr) {
        float fr[6];
        fr[0] = (float) frameResult.exerciseClass;
        fr[1] = frameResult.jointAngle;
        fr[2] = frameResult.formViolation ? 1.0f : 0.0f;
        fr[3] = (float) frameResult.violationType;
        fr[4] = (float)(frameResult.inferenceTimeNs / 1000000.0f); // convert to ms
        fr[5] = (float)(frameResult.cpuFallbackTimeNs / 1000000.0f);
        env->SetFloatArrayRegion(jframeResult, 0, 6, fr);
    }

    LOGI("inferSNPEWithResult E");
    return numberofhuman;
}
