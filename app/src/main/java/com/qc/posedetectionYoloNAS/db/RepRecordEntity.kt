// ============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// ============================================================================

package com.qc.posedetectionYoloNAS.db

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "workout_sessions")
data class WorkoutSession(
    @PrimaryKey(autoGenerate = true) val id: Int = 0,
    val startTimestamp : Long,
    val endTimestamp   : Long,
    val exerciseType   : String,
    val totalReps      : Int,
    val validReps      : Int,
    val avgPeakAngle   : Float,
    val runtime        : String   // "NPU" | "GPU" | "CPU"
)

@Entity(tableName = "rep_records")
data class RepRecordEntity(
    @PrimaryKey(autoGenerate = true) val id: Int = 0,
    val sessionId    : Int,
    val repNumber    : Int,
    val peakAngle    : Float,
    val formValid    : Boolean,
    val timestamp    : Long
)
