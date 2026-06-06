// ============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// ============================================================================

package com.qc.posedetectionYoloNAS

import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.bottomsheet.BottomSheetDialogFragment

/**
 * ExerciseSelectorFragment — bottom sheet with 5 exercise cards.
 *
 * Usage:
 *   ExerciseSelectorFragment.newInstance { exercise ->
 *       // handle selection
 *   }.show(supportFragmentManager, "exercise_selector")
 *
 * Also callable from Java via [OnExerciseSelectedListener]:
 *   ExerciseSelectorFragment.newInstance(listener).show(...)
 */
class ExerciseSelectorFragment : BottomSheetDialogFragment() {

    private var onExerciseSelected: OnExerciseSelectedListener? = null

    companion object {
        /** Kotlin-friendly factory. */
        fun newInstance(onSelected: (ExerciseType) -> Unit): ExerciseSelectorFragment =
            newInstance(OnExerciseSelectedListener { onSelected(it) })

        /** Java-friendly factory. */
        @JvmStatic
        fun newInstance(listener: OnExerciseSelectedListener): ExerciseSelectorFragment =
            ExerciseSelectorFragment().also { it.onExerciseSelected = listener }
    }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        val root = inflater.inflate(R.layout.fragment_exercise_selector, container, false)

        val recycler = root.findViewById<RecyclerView>(R.id.recyclerExercises)
        recycler.layoutManager = LinearLayoutManager(requireContext())
        recycler.adapter = ExerciseAdapter(ExerciseConfig.selectableExercises) { exercise ->
            onExerciseSelected?.onExerciseSelected(exercise)
            dismiss()
        }

        // "Auto-detect" option at the top
        root.findViewById<TextView>(R.id.tvAutoDetect).setOnClickListener {
            onExerciseSelected?.onExerciseSelected(ExerciseType.REST) // REST = auto-detect signal
            dismiss()
        }

        return root
    }

    override fun onStart() {
        super.onStart()
        dialog?.window?.navigationBarColor = Color.parseColor("#0F1117")
        dialog?.window?.setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
        view?.parent?.let { parent ->
            (parent as? View)?.setBackgroundColor(Color.parseColor("#0F1117"))
        }
    }

    // ---- Inner adapter ---------------------------------------------------

    private inner class ExerciseAdapter(
        private val items: List<ExerciseType>,
        private val onClick: (ExerciseType) -> Unit
    ) : RecyclerView.Adapter<ExerciseAdapter.VH>() {

        inner class VH(val view: View) : RecyclerView.ViewHolder(view) {
            val tvName: TextView = view.findViewById(R.id.tvExerciseName)
        }

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH =
            VH(LayoutInflater.from(parent.context)
                .inflate(R.layout.item_exercise_card, parent, false))

        override fun onBindViewHolder(holder: VH, position: Int) {
            val exercise = items[position]
            holder.tvName.text = exercise.displayName
            holder.view.setOnClickListener { onClick(exercise) }
        }

        override fun getItemCount(): Int = items.size
    }
}
