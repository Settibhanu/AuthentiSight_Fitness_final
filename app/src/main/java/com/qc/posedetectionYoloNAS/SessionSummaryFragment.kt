// ============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// ============================================================================

package com.qc.posedetectionYoloNAS

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.fragment.app.Fragment
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.qc.posedetectionYoloNAS.db.AppDatabase
import com.qc.posedetectionYoloNAS.db.RepRecordEntity
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * SessionSummaryFragment — shows stats for a completed workout session.
 *
 * Required argument: ARG_SESSION_ID (Int)
 */
class SessionSummaryFragment : Fragment() {

    companion object {
        private const val ARG_SESSION_ID = "session_id"

        fun newInstance(sessionId: Int): SessionSummaryFragment =
            SessionSummaryFragment().apply {
                arguments = Bundle().apply { putInt(ARG_SESSION_ID, sessionId) }
            }
    }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View = inflater.inflate(R.layout.fragment_session_summary, container, false)

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        val sessionId = arguments?.getInt(ARG_SESSION_ID) ?: return

        val tvExercise   = view.findViewById<TextView>(R.id.tvSummaryExercise)
        val tvTotalReps  = view.findViewById<TextView>(R.id.tvSummaryTotalReps)
        val tvValidReps  = view.findViewById<TextView>(R.id.tvSummaryValidReps)
        val tvAvgAngle   = view.findViewById<TextView>(R.id.tvSummaryAvgAngle)
        val tvRuntime    = view.findViewById<TextView>(R.id.tvSummaryRuntime)
        val recycler     = view.findViewById<RecyclerView>(R.id.recyclerReps)

        recycler.layoutManager = LinearLayoutManager(requireContext())

        val db = AppDatabase.getInstance(requireContext())

        lifecycleScope.launch(Dispatchers.IO) {
            val session = db.workoutDao().getSessionById(sessionId) ?: return@launch
            val reps    = db.workoutDao().getRepsForSession(sessionId)

            withContext(Dispatchers.Main) {
                tvExercise.text  = "Exercise: ${session.exerciseType}"
                tvTotalReps.text = "Total Reps: ${session.totalReps}"
                tvValidReps.text = "Valid Reps: ${session.validReps}"
                tvAvgAngle.text  = "Avg Peak Angle: %.1f°".format(session.avgPeakAngle)
                tvRuntime.text   = "Runtime: ${session.runtime}"
                recycler.adapter = RepListAdapter(reps)
            }
        }

        view.findViewById<View>(R.id.btnBackToCamera).setOnClickListener {
            parentFragmentManager.popBackStack()
        }
    }

    // ---- Rep list adapter ------------------------------------------------

    private inner class RepListAdapter(
        private val items: List<RepRecordEntity>
    ) : RecyclerView.Adapter<RepListAdapter.VH>() {

        private val dateFormat = SimpleDateFormat("HH:mm:ss", Locale.getDefault())

        inner class VH(val view: View) : RecyclerView.ViewHolder(view) {
            val tvRep  : TextView = view.findViewById(R.id.tvRepSummaryLine)
        }

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH =
            VH(LayoutInflater.from(parent.context)
                .inflate(R.layout.item_rep_record, parent, false))

        override fun onBindViewHolder(holder: VH, position: Int) {
            val rep = items[position]
            val time   = dateFormat.format(Date(rep.timestamp))
            val status = if (rep.formValid) "✓" else "✗"
            holder.tvRep.text =
                "Rep ${rep.repNumber}  |  %.1f°  |  $status  |  $time".format(rep.peakAngle)
        }

        override fun getItemCount(): Int = items.size
    }
}
