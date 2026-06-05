// ============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// ============================================================================

package com.qc.posedetectionYoloNAS;

/**
 * Java-friendly callback interface for exercise selection.
 * Used by {@link ExerciseSelectorFragment} so CameraFragment.java can implement it
 * with a standard SAM lambda without requiring kotlin-stdlib interop tricks.
 */
public interface OnExerciseSelectedListener {
    void onExerciseSelected(ExerciseType exercise);
}
