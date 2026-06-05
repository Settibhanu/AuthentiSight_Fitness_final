// ============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// ============================================================================

package com.qc.posedetectionYoloNAS

import android.content.Context
import com.qc.posedetectionYoloNAS.db.AppDatabase
import com.qc.posedetectionYoloNAS.db.RepRecordEntity
import com.qc.posedetectionYoloNAS.db.WorkoutSession
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

object WorkoutSessionStore {

    fun interface SessionSaveCallback {
        fun onSaved(sessionId: Int)

        fun onError(error: Throwable)
    }

    @JvmStatic
    fun saveSessionAsync(
        context: Context,
        startTimestamp: Long,
        endTimestamp: Long,
        exerciseType: String,
        runtime: String,
        repHistory: List<RepRecord>,
        callback: SessionSaveCallback? = null
    ) {
        val appContext = context.applicationContext

        CoroutineScope(SupervisorJob() + Dispatchers.IO).launch {
            try {
                val dao = AppDatabase.getInstance(appContext).workoutDao()
                val validReps = repHistory.count { it.formValid }
                val avgPeakAngle = if (repHistory.isNotEmpty()) {
                    repHistory.map { it.peakAngle }.average().toFloat()
                } else {
                    0f
                }

                val sessionId = dao.insertSession(
                    WorkoutSession(
                        startTimestamp = startTimestamp,
                        endTimestamp = endTimestamp,
                        exerciseType = exerciseType,
                        totalReps = repHistory.size,
                        validReps = validReps,
                        avgPeakAngle = avgPeakAngle,
                        runtime = runtime
                    )
                ).toInt()

                repHistory.forEach { rep ->
                    dao.insertRep(
                        RepRecordEntity(
                            sessionId = sessionId,
                            repNumber = rep.repNumber,
                            peakAngle = rep.peakAngle,
                            formValid = rep.formValid,
                            timestamp = rep.timestamp
                        )
                    )
                }

                callback?.let {
                    withContext(Dispatchers.Main) {
                        it.onSaved(sessionId)
                    }
                }
            } catch (error: Throwable) {
                callback?.let {
                    withContext(Dispatchers.Main) {
                        it.onError(error)
                    }
                }
            }
        }
    }
}