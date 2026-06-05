// ============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// ============================================================================

package com.qc.posedetectionYoloNAS

/**
 * Exercise types supported by the fitness coach app.
 * Class indices must match the C++ ExerciseClass enum in inference.h.
 */
enum class ExerciseType(val classIndex: Int, val displayName: String) {
    REST(0, "Rest"),
    BICEP_CURL(1, "Bicep Curl"),
    SQUAT(2, "Squat"),
    PUSHUP(3, "Push-up"),
    SHOULDER_PRESS(4, "Shoulder Press"),
    JUMPING_JACKS(5, "Jumping Jacks");

    val thresholds: ExerciseThresholds
        get() = ExerciseConfig.thresholds[this]
            ?: ExerciseThresholds(eccentricMin = 150f, concentricMax = 90f)

    companion object {
        fun fromIndex(index: Int): ExerciseType =
            values().firstOrNull { it.classIndex == index } ?: REST
    }
}

/**
 * Angle thresholds that define rep counting state transitions.
 *
 * @param eccentricMin  Angle above which we consider the joint in the "open / eccentric" phase.
 * @param concentricMax Angle below which we consider the joint in the "closed / concentric" phase.
 */
data class ExerciseThresholds(
    val eccentricMin: Float,   // e.g. 160° for most exercises
    val concentricMax: Float   // e.g. 45° for bicep curl
)

/**
 * Singleton config — single source of truth for thresholds shared between
 * the C++ angle engine and the Kotlin RepCounterEngine.
 */
object ExerciseConfig {

    val thresholds: Map<ExerciseType, ExerciseThresholds> = mapOf(
        ExerciseType.REST            to ExerciseThresholds(eccentricMin = 160f, concentricMax = 90f),
        ExerciseType.BICEP_CURL      to ExerciseThresholds(eccentricMin = 160f, concentricMax = 45f),
        ExerciseType.SQUAT           to ExerciseThresholds(eccentricMin = 160f, concentricMax = 90f),
        ExerciseType.PUSHUP          to ExerciseThresholds(eccentricMin = 160f, concentricMax = 90f),
        ExerciseType.SHOULDER_PRESS  to ExerciseThresholds(eccentricMin = 90f,  concentricMax = 160f),
        ExerciseType.JUMPING_JACKS   to ExerciseThresholds(eccentricMin = 140f, concentricMax = 30f)
    )

    /**
     * All exercises available for manual selection (excludes REST).
     */
    val selectableExercises: List<ExerciseType> = listOf(
        ExerciseType.BICEP_CURL,
        ExerciseType.SQUAT,
        ExerciseType.PUSHUP,
        ExerciseType.SHOULDER_PRESS,
        ExerciseType.JUMPING_JACKS
    )
}
