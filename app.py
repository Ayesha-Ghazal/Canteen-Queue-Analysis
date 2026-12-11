
import streamlit as st
import pandas as pd
from newton_forward import run_newton_forward   # file ke top par
from trapezoidal import trapezoidal_rule
from simulation import compare_scenarios
from analysis import (
    compute_rates,
    arrivals_per_period,
    recommend_counters,
    build_report_text,
)
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Canteen Queue Analysis",
    page_icon="🍽️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.main {
    background-color: #f7f8fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.dashboard-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
    min-height: 135px;
}

.dashboard-card h4 {
    color: #64748b !important;
    font-size: 15px;
}

.dashboard-card h2 {
    color: #172554 !important;
}

.dashboard-card p {
    color: #64748b !important;
}

.module-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
    min-height: 125px;
}

.module-card h4 {
    color: #172554 !important;
}

.module-card p {
    color: #64748b !important;
}

</style>
""", unsafe_allow_html=True)


# Sidebar
st.sidebar.title("🍽️ Canteen Queue")
st.sidebar.caption("Analysis & Optimization System")
st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Dataset Upload",
        "Data Preview",
        "Data Preprocessing",
        "Numerical Analysis",
        "Queue Simulation",
        "Visualizations",
        "Final Report"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Numerical Analysis Project")
st.sidebar.caption("Fall 2026")


# Dashboard
if page == "Dashboard":

    st.title("Campus Canteen Queue Analysis")
    st.write(
        "Monitor customer arrivals, analyze waiting times "
        "and evaluate service counter performance."
    )

    st.divider()

    # Dashboard Metrics

    # Total customers from uploaded dataset
    if "uploaded_df" in st.session_state:
        total_customers = len(st.session_state["uploaded_df"])
    else:
        total_customers = 0

    # Average waiting and service time
    if "processed_df" in st.session_state:

        df = st.session_state["processed_df"]

        avg_waiting = (
            df["Waiting_Time"].mean()
            if "Waiting_Time" in df.columns
            else None
        )

        avg_service = (
            df["Service_Time"].mean()
            if "Service_Time" in df.columns
            else None
        )

    else:
        avg_waiting = None
        avg_service = None

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="dashboard-card">
            <h4>Total Customers</h4>
            <h2>{total_customers}</h2>
            <p>Uploaded dataset records</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        waiting_value = (
            f"{avg_waiting:.2f} min"
            if avg_waiting is not None and pd.notna(avg_waiting)
            else "--"
        )

        st.markdown(f"""
        <div class="dashboard-card">
            <h4>Average Waiting Time</h4>
            <h2>{waiting_value}</h2>
            <p>Customer waiting duration</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        service_value = (
            f"{avg_service:.2f} min"
            if avg_service is not None and pd.notna(avg_service)
            else "--"
        )

        st.markdown(f"""
        <div class="dashboard-card">
            <h4>Average Service Time</h4>
            <h2>{service_value}</h2>
            <p>Customer service duration</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Application Modules")

    # Module cards
    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="module-card">
            <h4>📁 Dataset Management</h4>
            <p>Upload CSV or Excel files and preview customer records.</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.markdown("""
        <div class="module-card">
            <h4>🧮 Numerical Analysis</h4>
            <p>View Newton Forward and Trapezoidal Rule results.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="module-card">
            <h4>🧹 Data Preprocessing</h4>
            <p>Clean and prepare customer arrival and service data.</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.markdown("""
        <div class="module-card">
            <h4>📊 Queue Simulation & Charts</h4>
            <p>Compare counter scenarios and analyze queue performance.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.info(
        "Start by uploading a customer queue dataset "
        "to begin the analysis."
    )


# Dataset Upload
elif page == "Dataset Upload":

    st.title("Dataset Upload")
    st.write(
        "Upload a customer queue dataset in CSV or Excel format."
    )

    st.divider()

    st.subheader("Upload Your Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)

            else:
                df = pd.read_excel(uploaded_file)

            # Save uploaded dataset
            st.session_state["uploaded_df"] = df

            # Clear previous processing results
            for key in ["cleaned_df", "formatted_df", "processed_df"]:
                st.session_state.pop(key, None)

            st.success("Dataset uploaded successfully!")

            st.subheader("Dataset Information")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Total Records", len(df))

            with col2:
                st.metric("Total Columns", len(df.columns))

            st.write("File Name:", uploaded_file.name)

            st.info(
                "Your dataset has been uploaded. "
                "You can now proceed to Data Preview."
            )

        except Exception as e:
            st.error(f"Unable to read the file: {e}")


# Data Preview
elif page == "Data Preview":

    st.title("Dataset Preview")
    st.write(
        "View and examine the uploaded customer queue dataset."
    )

    st.divider()

    if "uploaded_df" in st.session_state:

        df = st.session_state["uploaded_df"]

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Records", len(df))

        with col2:
            st.metric("Total Columns", len(df.columns))

        with col3:
            st.metric("Missing Values", int(df.isnull().sum().sum()))

        st.divider()

        st.subheader("Available Columns")
        st.write(list(df.columns))

        st.divider()

        st.subheader("Complete Dataset")

        st.dataframe(
            df,
            use_container_width=True,
            height=400
        )

        st.divider()

        st.subheader("Data Types")

        data_types = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values
        })

        st.dataframe(
            data_types,
            use_container_width=True
        )

    else:

        st.warning(
            "No dataset uploaded yet. "
            "Please upload a dataset first."
        )

        st.info("Go to Dataset Upload from the sidebar.")


# Data Preprocessing
elif page == "Data Preprocessing":

    st.title("Data Preprocessing")
    st.write(
        "Clean and prepare the uploaded dataset for numerical analysis."
    )

    st.divider()

    if "uploaded_df" not in st.session_state:

        st.warning("Please upload a dataset first.")

    else:

        df = st.session_state["uploaded_df"].copy()

        st.subheader("1. Data Quality Check")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Records", len(df))

        with col2:
            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

        with col3:
            st.metric(
                "Duplicate Records",
                int(df.duplicated().sum())
            )

        st.subheader("2. Clean Dataset")

        if st.button("Clean Missing and Duplicate Records"):

            df = df.drop_duplicates()
            df = df.dropna()

            st.session_state["cleaned_df"] = df

            # Clear previous results after cleaning
            st.session_state.pop("formatted_df", None)
            st.session_state.pop("processed_df", None)

            st.success("Dataset cleaned successfully!")

        if "cleaned_df" in st.session_state:

            df = st.session_state["cleaned_df"]

            st.write("Cleaned Dataset Preview")
            st.dataframe(df, use_container_width=True)

            st.download_button(
                "Download Cleaned Dataset",
                data=df.to_csv(index=False),
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

        st.divider()

        st.subheader("3. Date and Time Formatting")

        required_columns = [
            "Arrival_Time",
            "Service_Start_Time",
            "Service_End_Time"
        ]

        if all(col in df.columns for col in required_columns):

            if st.button("Convert Time Columns"):

                formatted_df = df.copy()

                for col in required_columns:
                    formatted_df[col] = pd.to_datetime(
                        formatted_df[col],
                        errors="coerce"
                    )

                st.session_state["formatted_df"] = formatted_df

                # Clear old processed results
                st.session_state.pop("processed_df", None)

                st.success("Time columns converted successfully!")

                st.dataframe(
                    formatted_df[required_columns],
                    use_container_width=True
                )

        else:

            st.warning(
                "Required time columns are missing. "
                "Column mapping will be added in a later step."
            )

        st.divider()

        st.subheader("4. Calculate Queue Time Values")

        if "formatted_df" in st.session_state:

            if st.button("Calculate Waiting and Service Time"):

                result_df = st.session_state["formatted_df"].copy()

                result_df = result_df.sort_values("Arrival_Time")

                result_df["Waiting_Time"] = (
                    result_df["Service_Start_Time"]
                    - result_df["Arrival_Time"]
                ).dt.total_seconds() / 60

                result_df["Service_Time"] = (
                    result_df["Service_End_Time"]
                    - result_df["Service_Start_Time"]
                ).dt.total_seconds() / 60

                result_df["Interarrival_Time"] = (
                    result_df["Arrival_Time"]
                    .diff()
                    .dt.total_seconds() / 60
                )

                st.session_state["processed_df"] = result_df

                st.success("Queue time calculations completed!")

                st.dataframe(
                    result_df,
                    use_container_width=True
                )

        else:

            st.info(
                "Convert time columns first to calculate queue time values."
            )


# Numerical Analysis
elif page == "Numerical Analysis":

    st.title("Numerical Analysis")
    st.write(
        "Apply numerical methods to analyze queue length "
        "and estimate waiting patterns."
    )

    st.divider()

    if "processed_df" not in st.session_state:

        st.warning(
            "Please complete Data Preprocessing first "
            "to make your dataset available for analysis."
        )

    else:

        st.success("Processed dataset is available for analysis.")

        st.subheader("Dataset for Numerical Analysis")

        df = st.session_state["processed_df"]

        st.dataframe(df, use_container_width=True)

        st.divider()

        st.subheader("1. Newton Forward Interpolation")

        st.write(
            "Queue length is counted at equally spaced times (every h minutes). "
            "Newton Forward Interpolation then estimates the queue length "
            "between those recorded points."
        )

        interval = st.selectbox(
            "Time interval h (minutes)", [1, 2, 5, 10], index=2,
            key="interval_choice"
        )

        out = run_newton_forward(df, interval_minutes=interval)
        st.session_state["newton_out"] = out

        mid = out["results"]
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Interpolation Method", "Newton Forward")
        with col2:
            st.metric("Points Estimated", len(mid))
        with col3:
            st.metric(
                "Average Estimated Queue Length",
                round(float(mid["Estimated_Queue_Length"].mean()), 2)
            )

        st.write("**Recorded queue length at equal time steps**")
        st.dataframe(out["series"], use_container_width=True)

        st.write("**Estimated queue length at intermediate times**")
        st.dataframe(mid, use_container_width=True)

        with st.expander("Show forward difference table"):
            st.dataframe(out["diff_table"], use_container_width=True)

        st.divider()

        st.subheader("2. Trapezoidal Rule")

        st.write(
            "The area under the queue length versus time curve is the total "
            "waiting burden (customer-minutes). "
            "Formula: Area = (h/2) x [y0 + yn + 2(y1 + ... + y(n-1))]"
        )

        trap = trapezoidal_rule(
            out["series"]["Time_Minutes"].to_numpy(),
            out["series"]["Queue_Length"].to_numpy()
        )
        st.session_state["trap"] = trap

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "Queue Burden (customer-minutes)",
                round(float(trap["area"]), 2)
            )
        with col2:
            st.metric(
                "Average Queue Length",
                round(float(trap["avg_queue"]), 2)
            )
        with col3:
            st.metric("Intervals (n) / Step (h)", f"{trap['n']} / {trap['h']:g}")

        st.divider()

        st.subheader("Numerical Analysis Results")

        st.dataframe(
            pd.DataFrame({
                "Method": [
                    "Newton Forward Interpolation",
                    "Trapezoidal Rule"
                ],
                "Result": [
                    f"Avg estimated queue length = "
                    f"{mid['Estimated_Queue_Length'].mean():.2f}",
                    f"Queue burden = {trap['area']:.2f} customer-minutes"
                ],
                "Status": ["Completed", "Completed"]
            }),
            use_container_width=True
        )


# Queue Simulation
elif page == "Queue Simulation":

    st.title("Queue Simulation")
    st.write(
        "Compare customer waiting patterns with different "
        "numbers of service counters."
    )

    st.divider()

    if "processed_df" not in st.session_state:

        st.warning(
            "Please upload and preprocess a dataset first."
        )

    else:

        st.success("Processed dataset is ready for simulation.")

        st.subheader("Simulation Settings")

        col1, col2 = st.columns(2)

        with col1:
            st.selectbox(
                "Select Number of Service Counters",
                [1, 2, 3],
                key="counter_selection"
            )

        with col2:
            st.selectbox(
                "Customer Service Rule",
                ["First Come, First Served (FCFS)"],
                key="service_rule"
            )

        st.divider()

        st.subheader("Counter Scenarios")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Scenario 1", "1 Counter")

        with col2:
            st.metric("Scenario 2", "2 Counters")

        with col3:
            st.metric("Scenario 3", "3 Counters")

        st.divider()

        st.subheader("Simulation Results")

        results_df = compare_scenarios(st.session_state["processed_df"])
        st.session_state["sim_results"] = results_df
        st.dataframe(results_df, use_container_width=True)

        chosen = st.session_state.get("counter_selection", 1)
        row = results_df[results_df["Counters"] == chosen].iloc[0]
        st.write(f"**Selected scenario: {chosen} counter(s)**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Waiting Time", f"{row['Avg Waiting Time (min)']:.2f} min")
        c2.metric("Avg Queue Length", f"{row['Avg Queue Length']:.2f}")
        c3.metric("Utilization", f"{row['Utilization %']:.1f}%")

        fig = px.bar(
            results_df, x="Counters", y="Avg Waiting Time (min)",
            text="Avg Waiting Time (min)",
            title="Staffing level vs average waiting time"
        )
        fig.update_xaxes(type="category")
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("Recommended Staffing")

        c1, c2 = st.columns(2)
        with c1:
            max_wait = st.number_input(
                "Maximum acceptable average wait (minutes)",
                min_value=0.1, value=2.0, step=0.5
            )
        with c2:
            min_util = st.number_input(
                "Minimum counter utilization (%)",
                min_value=0.0, max_value=100.0, value=50.0, step=5.0
            )

        best, why = recommend_counters(results_df, max_wait, min_util)
        st.session_state["recommendation"] = (best, why)

        st.success(f"Recommended: {best} service counter(s)")
        st.write(why)


# Visualizations
elif page == "Visualizations":

    st.title("Data Visualizations")
    st.write(
        "Visual representation of customer arrivals, "
        "waiting time, service time, and queue length."
    )

    st.divider()

    if "processed_df" not in st.session_state:

        st.warning(
            "Please upload and preprocess a dataset first "
            "to view visualizations."
        )

    else:

        df = st.session_state["processed_df"]

        st.success("Processed dataset is available for visualization.")

        st.subheader("1. Customer Waiting Time")

        if "Waiting_Time" in df.columns:

            st.line_chart(
                df["Waiting_Time"].reset_index(drop=True),
                x_label="Customer",
                y_label="Waiting Time (Minutes)"
            )

        st.divider()

        st.subheader("2. Customer Service Time")

        if "Service_Time" in df.columns:

            st.bar_chart(
                df["Service_Time"].reset_index(drop=True),
                x_label="Customer",
                y_label="Service Time (Minutes)"
            )

        st.divider()

        st.subheader("3. Customer Interarrival Time")

        if "Interarrival_Time" in df.columns:

            st.line_chart(
                df["Interarrival_Time"].reset_index(drop=True),
                x_label="Customer",
                y_label="Interarrival Time (Minutes)"
            )

        st.divider()

        st.subheader("4. Queue Length Analysis")

        out = run_newton_forward(df, interval_minutes=5)
        series = out["series"]
        est = out["results"]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=series["Time_Minutes"], y=series["Queue_Length"],
            mode="lines+markers", name="Recorded (every 5 min)"
        ))
        fig.add_trace(go.Scatter(
            x=est["Time_Minutes"], y=est["Estimated_Queue_Length"],
            mode="markers", name="Newton Forward estimate",
            marker=dict(symbol="diamond", size=9)
        ))
        fig.update_layout(
            xaxis_title="Time (minutes)", yaxis_title="Queue length",
            title="Queue length over time"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("5. Customer Arrival Rate by Time Period")

        arr = arrivals_per_period(df, minutes=5)
        fig = px.bar(
            arr, x="Time_Slot_Start_Min", y="Customers_Arrived",
            labels={
                "Time_Slot_Start_Min": "Minutes since first arrival",
                "Customers_Arrived": "Customers arrived (per 5 min)"
            }
        )
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("6. Staffing Level vs Waiting Time")

        sim_df = compare_scenarios(df)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.line(
                sim_df, x="Counters", y="Avg Waiting Time (min)", markers=True,
                title="Average waiting time"
            )
            fig.update_xaxes(dtick=1)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(
                sim_df, x="Counters", y="Avg Queue Length",
                title="Average queue length"
            )
            fig.update_xaxes(type="category")
            st.plotly_chart(fig, use_container_width=True)


# Final Report
elif page == "Final Report":

    st.title("Final Analysis Report")
    st.write(
        "Summary of campus canteen queue analysis "
        "and simulation results."
    )

    st.divider()

    if "processed_df" not in st.session_state:

        st.warning(
            "Please upload and preprocess a dataset "
            "to generate the final report."
        )

    else:

        df = st.session_state["processed_df"]

        st.success("Processed dataset is available.")

        st.subheader("1. Dataset Summary")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Customers", len(df))

        with col2:
            st.metric(
                "Total Dataset Columns",
                len(df.columns)
            )

        st.divider()

        st.subheader("2. Queue Performance Summary")

        col1, col2 = st.columns(2)

        with col1:

            if "Waiting_Time" in df.columns:

                avg_wait = df["Waiting_Time"].mean()

                st.metric(
                    "Average Waiting Time",
                    f"{avg_wait:.2f} minutes"
                    if pd.notna(avg_wait)
                    else "N/A"
                )

        with col2:

            if "Service_Time" in df.columns:

                avg_service = df["Service_Time"].mean()

                st.metric(
                    "Average Service Time",
                    f"{avg_service:.2f} minutes"
                    if pd.notna(avg_service)
                    else "N/A"
                )

        st.divider()

        rates = compute_rates(df)
        c1, c2, c3 = st.columns(3)
        c1.metric("Arrival Rate", f"{rates['arrival_rate']:.3f} /min")
        c2.metric("Service Rate", f"{rates['service_rate']:.3f} /min")
        c3.metric("Utilization (data)", f"{rates['utilization_pct']:.1f}%")
        if rates["utilization_pct"] > 100:
            st.caption(
                "Utilization above 100% means customers arrive faster than "
                "the counter(s) in the data can serve them, so the queue keeps growing."
            )

        st.divider()

        out = run_newton_forward(df, interval_minutes=5)
        series = out["series"]
        trap = trapezoidal_rule(
            series["Time_Minutes"].to_numpy(),
            series["Queue_Length"].to_numpy()
        )
        sim_df = compare_scenarios(df)
        best, why = recommend_counters(sim_df)

        st.subheader("3. Numerical Analysis Results")

        c1, c2 = st.columns(2)
        c1.metric(
            "Newton Forward: avg estimated queue",
            round(float(out["results"]["Estimated_Queue_Length"].mean()), 2)
        )
        c2.metric(
            "Trapezoidal: queue burden (customer-min)",
            round(float(trap["area"]), 2)
        )
        st.dataframe(out["results"], use_container_width=True)

        st.divider()

        st.subheader("4. Queue Simulation Results")
        st.dataframe(sim_df, use_container_width=True)

        st.divider()

        st.subheader("5. Final Recommendation")
        st.success(f"Recommended: {best} service counter(s)")
        st.write(why)

        st.divider()

        st.subheader("6. Download Report Data")

        report_text = build_report_text(df, rates, out, trap, sim_df, best, why)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button(
                "Download Final Report (.txt)",
                data=report_text,
                file_name="canteen_final_report.txt",
                mime="text/plain"
            )
        with c2:
            st.download_button(
                "Download Simulation Results (.csv)",
                data=sim_df.to_csv(index=False),
                file_name="simulation_results.csv",
                mime="text/csv"
            )
        with c3:
            st.download_button(
                "Download Processed Dataset (.csv)",
                data=df.to_csv(index=False),
                file_name="canteen_queue_analysis.csv",
                mime="text/csv"
            )

else:

    st.title(page)
    st.info(f"{page} module will be available here.")
