# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair==6.4.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "statsmodels==0.15.0",
# ]
# ///
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    return alt, mo, np, pd, sm, variance_inflation_factor


@app.cell
def _(pd):
    housing_url = "https://docs.google.com/spreadsheets/d/1ukb1SaK9dXMIxZcMAMDv3yNkVZU_yW6duEvxJCgGPs8/export?format=csv&gid=564092862"
    names_url = "https://docs.google.com/spreadsheets/d/166CSEyf-4VMhnh-7zUbxA1gt7oIegydKIBZEJf2qqBs/export?format=csv&gid=768682941"

    house_raw = pd.read_csv(housing_url)

    # readable column names: original -> new
    column_names = pd.read_csv(names_url)
    house_raw = house_raw.rename(columns=dict(zip(column_names["original"], column_names["new"])))
    return (house_raw,)


@app.cell
def _(house_raw):
    # Identify numerical and text columns
    numeric_columns = house_raw.select_dtypes(include="number").columns.tolist()
    text_columns = house_raw.select_dtypes(exclude="number").columns.tolist()

    # Exclude ID and target variable from numerical predictors
    numeric_predictors = [
        col for col in numeric_columns
        if col not in ["id", "sale_price", "dwelling_class"]
    ]
    return numeric_predictors, text_columns


@app.cell
def _(alt, house_raw):
    # Create a summary table with counts and percentages

    # Count missing values in each column
    missing = house_raw.isna().sum()

    # Keep only columns with missing values and sort them
    missing = missing[missing > 0].reset_index()
    missing.columns = ["column", "missing"]

    # Create a summary chart with counts and percentages
    Missing_values = alt.Chart(missing).mark_bar().encode(
            x=alt.X("missing:Q", title="number of houses with NaN"),
            y=alt.Y("column:N", sort="-x", title=None),
            tooltip=["column", "missing"],
        ).properties(title="Missing values per column", width=500)
    return (missing,)


@app.cell
def _(alt, housing):
    # Visualise the distribution of house sale prices
    price_hist = alt.Chart(housing[["sale_price"]]).mark_bar().encode(
        x=alt.X("sale_price:Q", bin=alt.Bin(maxbins=50), title="Sale price ($)"),
        y=alt.Y("count():Q", title="Number of houses"),
        tooltip=[
            alt.Tooltip("sale_price:Q", bin=alt.Bin(maxbins=50), title="Sale price range"),
            alt.Tooltip("count():Q", title="Number of houses")
        ]
    ).properties(
        width=450,
        height=250,
        title="Number of Houses by Sale Price"
    )
    return (price_hist,)


@app.cell
def _(house_raw, text_columns):
    # DATA CLEANING: Handle missing values

    # 1. Create a fresh copy of the original dataset
    housing = house_raw.copy()

    # 2. Fill missing values in text columns with "None",
    # except electrical, which has one genuinely missing value.
    text_columns_to_fill = [
        col for col in text_columns if col != "electrical"
    ]

    housing[text_columns_to_fill] = (
        housing[text_columns_to_fill].fillna("None")
    )

    # 3. Fill the missing electrical value with its most frequent category
    housing["electrical"] = housing["electrical"].fillna(
        housing["electrical"].mode()[0]
    )

    # 4. Fill missing numerical values
    housing["lot_frontage"] = housing["lot_frontage"].fillna(
        housing["lot_frontage"].median()
    )

    housing["masonry_area"] = housing["masonry_area"].fillna(0)
    return (housing,)


@app.cell
def _(alt, housing, numeric_predictors):
    # Visualise correlations between numerical predictors using a heatmap
    corr_long = (
        housing[numeric_predictors].corr().round(2)
        .reset_index()
        .melt(id_vars="index", var_name="variable 2", value_name="r")
        .rename(columns={"index": "variable 1"})
    )

    a = alt.Chart(corr_long).mark_rect().encode(
        x=alt.X("variable 1:N", sort=numeric_predictors, title=None),
        y=alt.Y("variable 2:N", sort=numeric_predictors, title=None),
        color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 1], scheme="redblue")),
        tooltip=["variable 1", "variable 2", "r"],
    ).properties(
        width=550,
        height=550,
        title="Correlation Heatmap – Numerical Predictors"
    )


@app.cell
def _(housing, pd):
    # Create a separate copy of the cleaned dataset for encoding
    housing_encoded = housing.copy()


    # 1. Define the numerical order for quality categories
    # Quality scale: absence, poor, fair, typical, good, excellent
    quality_mapping = {
        "None": 0,
        "Po": 1,
        "Fa": 2,
        "TA": 3,
        "Gd": 4,
        "Ex": 5
    }

    # 2. Define mappings for all ordered categorical variables
    ordered_mappings = {
        "exterior_quality": quality_mapping,
        "exterior_condition": quality_mapping,
        "basement_quality": quality_mapping,
        "basement_condition": quality_mapping,
        "heating_quality": quality_mapping,
        "kitchen_quality": quality_mapping,
        "fireplace_quality": quality_mapping,
        "garage_quality": quality_mapping,
        "garage_condition": quality_mapping,

        # Lot shape: regular to increasingly irregular
        "lot_shape": {"Reg": 1, "IR1": 2, "IR2": 3, "IR3": 4},

        # Land slope: gentle to severe
        "land_slope": {"Gtl": 1, "Mod": 2, "Sev": 3},

        # Basement exposure: no exposure to good exposure
        "basement_exposure": {
            "None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4
        },

        # Functionality: severe to typical
        "functional": {
            "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4,
            "Min2": 5, "Min1": 6, "Typ": 7
        },

        # Garage finish: unfinished to finished
        "garage_finish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},

        # Driveway: dirt/gravel, partial pavement, paved
        "paved_drive": {"N": 1, "P": 2, "Y": 3}
    }


    # 3. Convert ordered categories into numerical values
    for ordered_col, category_mapping in ordered_mappings.items():
        housing_encoded[ordered_col] = (
            housing_encoded[ordered_col]
            .map(category_mapping)
        )


    # 4. Select unordered categorical variables
    # These categories do not have a natural numerical order.
    unordered_columns = [
        "zoning",
        "alley",
        "land_contour",
        "lot_config",
        "neighborhood",
        "condition_1",
        "building_type",
        "house_style",
        "roof_style",
        "exterior_1",
        "exterior_2",
        "masonry_type",
        "foundation",
        "central_air",
        "electrical",
        "garage_type",
        "fence",
        "basement_finish_type_1",
        "dwelling_class"
    ]


    # 5. Convert unordered categories into dummy variables
    # drop_first=True removes one reference category per variable.
    housing_encoded = pd.get_dummies(
        housing_encoded,
        columns=unordered_columns,
        drop_first=True,
        dtype=int
    )
    return housing_encoded, unordered_columns


@app.cell
def _(housing_encoded):
    # STEP 5: Check correlations with overall_quality

    quality_columns = [
        "overall_quality",
        "exterior_quality",
        "exterior_condition",
        "basement_quality",
        "basement_condition",
        "heating_quality",
        "kitchen_quality",
        "fireplace_quality",
        "garage_quality"
    ]

    quality_correlations = (
        housing_encoded[quality_columns]
        .corr()["overall_quality"]
        .sort_values(ascending=False)
    )
    return (quality_columns,)


@app.cell
def _(housing_encoded, pd, quality_columns, variance_inflation_factor):
    # STEP 6: Calculate VIF for overall and other quality variables

    quality_data = housing_encoded[quality_columns].dropna()

    quality_vif = pd.DataFrame()
    quality_vif["Variable"] = quality_data.columns
    quality_vif["VIF"] = [
        variance_inflation_factor(quality_data.values, i)
        for i in range(quality_data.shape[1])
    ]

    return


@app.cell
def _(housing_encoded, np):
    # Select numerical and encoded predictors, excluding ID and target
    encoded_predictors = housing_encoded.select_dtypes(include="number").drop(
        columns=["id", "sale_price"],
        errors="ignore"
    )

    # Calculate the correlation matrix
    correlation_matrix = encoded_predictors.corr()

    # Keep only unique pairs to avoid duplicate correlations
    upper_triangle = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    )

    # Extract highly correlated predictor pairs (absolute correlation > 0.80)
    high_correlations = (
        upper_triangle.stack()
        .reset_index()
    )

    high_correlations.columns = [
        "Variable 1", "Variable 2", "Correlation"
    ]

    high_correlations = high_correlations[
        high_correlations["Correlation"].abs() > 0.80
    ].sort_values(
        by="Correlation",
        key=lambda values: values.abs(),
        ascending=False
    ).reset_index(drop=True)

    # Display highly correlated pairs

    return


@app.cell
def _(housing_encoded, np, pd, sm, variance_inflation_factor):
    # VIF ANALYSIS: Exclude ID, target and missing garage-year values

    # Select numerical predictors
    vif_data = housing_encoded.select_dtypes(include="number").drop(
        columns=["id", "sale_price"],
        errors="ignore"
    )

    # Exclude garage_year_built because its missing values
    # represent houses without garages
    vif_data = vif_data.drop(columns=["garage_year_built"], errors="ignore")

    # Check for any remaining missing or infinite values
    vif_data = vif_data.replace([np.inf, -np.inf], np.nan).dropna()

    # Add a constant
    vif_data = sm.add_constant(vif_data)

    # Calculate VIF
    vif_results = pd.DataFrame({
        "Variable": vif_data.columns,
        "VIF": [
            variance_inflation_factor(vif_data.values, i)
            for i in range(vif_data.shape[1])
        ]
    })

    # Exclude constant and sort by highest VIF
    vif_results = (
        vif_results[vif_results["Variable"] != "const"]
        .sort_values("VIF", ascending=False)
        .reset_index(drop=True)
    )


@app.cell
def _(housing_encoded):
    #Verify total and component area relationships

    living_area_check = (
        housing_encoded["living_area"]
        == housing_encoded["first_floor_area"]
        + housing_encoded["second_floor_area"]
        + housing_encoded["low_quality_area"]
    )

    basement_area_check = (
        housing_encoded["basement_area"]
        == housing_encoded["basement_finished_area_1"]
        + housing_encoded["basement_finished_area_2"]
        + housing_encoded["basement_unfinished_area"]
    )

    return


@app.cell
def _(housing_encoded):
    # Remove variables that duplicate information already represented by totals or other categories
    redundant_columns = [
        "first_floor_area",
        "second_floor_area",
        "low_quality_area",
        "basement_finished_area_1",
        "basement_finished_area_2",
        "basement_unfinished_area",
        "exterior_2_CBlock"
    ]

    # Remove all dwelling_class dummy variables because building_type is retained
    redundant_columns += [
        col for col in housing_encoded.columns
        if col.startswith("dwelling_class_")
    ]

    # Create a reduced dataset for the next multicollinearity check
    housing_reduced = housing_encoded.drop(
        columns=redundant_columns,
        errors="ignore"
    )
    return housing_reduced, redundant_columns


@app.cell
def _(housing_reduced, np, pd, sm, variance_inflation_factor):
    # VIF ANALYSIS: Calculate VIF for the reduced dataset

    # 1. Select numerical predictors, excluding ID and sale price
    vif_data_reduced = housing_reduced.select_dtypes(
        include="number"
    ).drop(
        columns=["id", "sale_price", "garage_year_built"],
        errors="ignore"
    )

    # 2. Replace infinite values and exclude rows with missing values
    vif_data_reduced = (
        vif_data_reduced
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    # 3. Add a constant for VIF calculation
    vif_data_reduced = sm.add_constant(vif_data_reduced)

    # 4. Calculate VIF for each predictor
    vif_results_reduced = pd.DataFrame({
        "Variable": vif_data_reduced.columns,
        "VIF": [
            variance_inflation_factor(vif_data_reduced.values, i)
            for i in range(vif_data_reduced.shape[1])
        ]
    })

    # 5. Exclude the constant and sort by highest VIF
    vif_results_reduced = (
        vif_results_reduced[
            vif_results_reduced["Variable"] != "const"
        ]
        .sort_values("VIF", ascending=False)
        .reset_index(drop=True)
    )

    # 6. Display the VIF results


@app.cell
def _(housing_reduced):
    # Remove highly redundant exterior and garage predictors
    # Keep exterior_1 and garage_quality as the retained variables.

    columns_to_remove = [
        col for col in housing_reduced.columns
        if col.startswith("exterior_2_")
    ]

    columns_to_remove.append("garage_condition")

    # Create the updated dataset
    housing_vif_reduced = housing_reduced.drop(
        columns=columns_to_remove,
        errors="ignore"
    )
    return (housing_vif_reduced,)


@app.cell
def _(housing_vif_reduced, np, pd, sm, variance_inflation_factor):
    # VIF ANALYSIS: Calculate VIF for the final reduced dataset

    # 1. Select numerical predictors, excluding ID, target and garage year
    vif_data_final = housing_vif_reduced.select_dtypes(
        include="number"
    ).drop(
        columns=["id", "sale_price", "garage_year_built"],
        errors="ignore"
    )

    # 2. Handle infinite and missing values for VIF calculation only
    vif_data_final = (
        vif_data_final
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    # 3. Add a constant
    vif_data_final = sm.add_constant(vif_data_final)

    # 4. Calculate VIF
    vif_results_final = pd.DataFrame({
        "Variable": vif_data_final.columns,
        "VIF": [
            variance_inflation_factor(vif_data_final.values, i)
            for i in range(vif_data_final.shape[1])
        ]
    })

    # 5. Exclude constant and sort by highest VIF
    vif_results_final = (
        vif_results_final[
            vif_results_final["Variable"] != "const"
        ]
        .sort_values("VIF", ascending=False)
        .reset_index(drop=True)
    )

    return


@app.cell
def _(df_model, housing_final, np, pd, sm, variance_inflation_factor):
    # ===========================================================
    # 數值變數 VIF 檢查
    # ===========================================================

    # 只選數值變數（非 dummy）
    numeric_only = [
        col for col in housing_final.select_dtypes(include="number").columns
        if col not in ["id", "sale_price", "garage_year_built"]
        and df_model[col].dropna().nunique() > 2    # 超過 2 個唯一值才是數值變數
    ]

    vif_numeric_data = housing_final[numeric_only].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    vif_numeric_data = sm.add_constant(vif_numeric_data)

    vif_numeric = pd.DataFrame({
        "Variable": vif_numeric_data.columns,
        "VIF": [
            variance_inflation_factor(vif_numeric_data.values, i)
            for i in range(vif_numeric_data.shape[1])
        ]
    })

    vif_numeric = (
        vif_numeric[vif_numeric["Variable"] != "const"]
        .sort_values("VIF", ascending=False)
        .reset_index(drop=True)
    )

    # 加上判斷欄位
    vif_numeric["Status"] = vif_numeric["VIF"].apply(
        lambda x: "🔴 嚴重 (>10)" if x > 10
        else "🟡" if x > 5
        else "🟢"
    )
    return (vif_numeric,)


@app.cell
def _():
    # STEP 8: Inspect total and component area variables

    area_columns = [
        "living_area",
        "first_floor_area",
        "second_floor_area",
        "low_quality_area",
        "basement_area",
        "basement_finished_area_1",
        "basement_finished_area_2",
        "basement_unfinished_area"
    ]


@app.cell
def _(housing_vif_reduced):
    # STEP 6: Prepare the numerical dataset for Person 2

    # Remove excluded categorical variables
    excluded_columns = [
        "street",
        "utilities",
        "condition_2",
        "roof_material",
        "basement_finish_type_2",
        "heating",
        "pool_quality",
        "misc_feature",
        "sale_type",
        "sale_condition"
    ]

    housing_final = housing_vif_reduced.drop(
        columns=excluded_columns,
        errors="ignore"
    )
    return (housing_final,)


@app.cell
def _(housing_final):
    EXCLUDE = ["id", "sale_price", "garage_year_built"]

    numeric_cols = [
        c for c in housing_final.select_dtypes(include="number").columns
        if c not in EXCLUDE
    ]

    df_model = housing_final[["sale_price"] + numeric_cols].dropna().copy()
    df_model = df_model[df_model["sale_price"] > 0].reset_index(drop=True)
    return df_model, numeric_cols


@app.cell
def _(np, sm):
    def fit_gamma_glm(predictors, data):
        X_df = data[predictors].astype(float).copy()
        X_df.columns = [f"x{i}" for i in range(len(predictors))]
        X = sm.add_constant(X_df, has_constant="add")
        y = data["sale_price"].astype(float)
        model = sm.GLM(
            y, X,
            family=sm.families.Gamma(link=sm.families.links.Log())
        )
        return model.fit(maxiter=300, disp=False)

    def model_metrics(result, data, predictors):
        y     = data["sale_price"].astype(float)
        y_hat = result.fittedvalues         
        mae     = float(np.mean(np.abs(y - y_hat)))
        aic     = result.aic
        dev_exp = 1 - result.deviance / result.null_deviance
        return {
            "AIC":    round(aic, 2),
            "MAE":    round(mae, 2),
            "DevExp": round(dev_exp, 6),
            "n_pred": len(predictors)
        }

    def get_pvals(result, predictors):
        pvals_raw = result.pvalues.drop("const", errors="ignore")
        xname_map = {f"x{i}": predictors[i] for i in range(len(predictors))}
        return pvals_raw.rename(index=xname_map)

    return fit_gamma_glm, get_pvals, model_metrics


@app.cell
def _(df_model, fit_gamma_glm, model_metrics, numeric_cols):
    res_full = fit_gamma_glm(numeric_cols, df_model)
    m_full   = model_metrics(res_full, df_model, numeric_cols)
    return (m_full,)


@app.cell
def _(
    df_model,
    fit_gamma_glm,
    get_pvals,
    m_full,
    model_metrics,
    numeric_cols,
    pd,
):
    P_THRESHOLD   = 0.05
    current_preds = numeric_cols.copy()

    reduction_log = [{
        "Step":               0,
        "Variable Removed":   "— (Full Model)",
        "# Predictors":       m_full["n_pred"],
        "AIC":                m_full["AIC"],
        "MAE":                m_full["MAE"],
        "Deviance Explained": m_full["DevExp"],
    }]

    step = 0
    while True:
        step += 1

        res   = fit_gamma_glm(current_preds, df_model)
        pvals = get_pvals(res, current_preds)

        worst_var = pvals.idxmax()
        worst_p   = pvals.max()

        # 所有變數都顯著 → 停止
        if worst_p <= P_THRESHOLD:
            break

        # 先記錄這輪指標（res 是用移除前的變數跑的）
        m = model_metrics(res, df_model, current_preds)

        # 再移除變數
        current_preds = [p for p in current_preds if p != worst_var]

        reduction_log.append({
            "Step":               step,
            "Variable Removed":   f"{worst_var}  (p={worst_p:.4f})",
            "# Predictors":       len(current_preds),
            "AIC":                m["AIC"],
            "MAE":                m["MAE"],
            "Deviance Explained": m["DevExp"],
        })

        if len(current_preds) == 0:
            break


    df_log    = pd.DataFrame(reduction_log)
    return df_log, reduction_log


@app.cell
def _(alt, df_log, mo, pd):

    min_aic_line = (
        alt.Chart(pd.DataFrame({"AIC": [df_log["AIC"].min()]}))
        .mark_rule(color="#E07A5F", strokeDash=[5, 3], strokeWidth=1.5)
        .encode(y="AIC:Q")
    )

    step_line = (
        alt.Chart(df_log)
        .mark_line(point=True, color="#2E86AB", strokeWidth=2)
        .encode(
            x=alt.X("Step:O",  title="Elimination Step"),
            y=alt.Y("AIC:Q",   title="AIC",
                    scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Step:O",             title="Step"),
                alt.Tooltip("Variable Removed:N",  title="Removed"),
                alt.Tooltip("# Predictors:Q",      title="# Predictors"),
                alt.Tooltip("AIC:Q",               format=",.2f"),
            ]
        )
    )

    c = mo.ui.altair_chart(
        (step_line + min_aic_line)
        .properties(
            title="AIC at Each Elimination Step",
            width=700, height=350
        )
    )
    return min_aic_line, step_line


@app.cell
def _(alt, df_log):

    mae_line = (
        alt.Chart(df_log)
        .mark_line(point=True, color="#3BB273", strokeWidth=2)
        .encode(
            x=alt.X("Step:O",  title="Elimination Step"),
            y=alt.Y("MAE:Q",   title="MAE (USD)",
                    scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Step:O",             title="Step"),
                alt.Tooltip("Variable Removed:N",  title="Removed"),
                alt.Tooltip("# Predictors:Q",      title="# Predictors"),
                alt.Tooltip("MAE:Q",               format="$,.2f"),
            ]
        )
        .properties(
            title="MAE at Each Elimination Step",
            width=700, height=350
        )
    )
    return (mae_line,)


@app.cell
def _(alt, df_log):
    # ===========================================================
    # PERSON 2 — STEP 7: 圖三 Deviance Explained vs 步驟
    # ===========================================================

    df_log_pct = df_log.copy()
    df_log_pct["DevExp_%"] = df_log_pct["Deviance Explained"] * 100

    dev_line = (
        alt.Chart(df_log_pct)
        .mark_line(point=True, color="#9B5DE5", strokeWidth=2)
        .encode(
            x=alt.X("Step:O",    title="Elimination Step"),
            y=alt.Y("DevExp_%:Q", title="Deviance Explained (%)",
                    scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Step:O",             title="Step"),
                alt.Tooltip("Variable Removed:N",  title="Removed"),
                alt.Tooltip("# Predictors:Q",      title="# Predictors"),
                alt.Tooltip("DevExp_%:Q",          format=".2f", title="DevExp (%)"),
            ]
        )
        .properties(
            title="Deviance Explained at Each Elimination Step",
            width=700, height=350
        )
    )
    return (dev_line,)


@app.cell
def _(df_log, pd):

    step_50 = df_log[df_log["Step"] == 50].iloc[0]
    step_61 = df_log[df_log["Step"] == 61].iloc[0]

    compare_steps = pd.DataFrame([
        {
            "Model":               "Step 50 Model",
            "# Predictors":        int(step_50["# Predictors"]),
            "AIC":                 step_50["AIC"],
            "MAE":                 step_50["MAE"],
            "Deviance Explained":  step_50["Deviance Explained"],
        },
        {
            "Model":               "Step 61 Model (Final)",
            "# Predictors":        int(step_61["# Predictors"]),
            "AIC":                 step_61["AIC"],
            "MAE":                 step_61["MAE"],
            "Deviance Explained":  step_61["Deviance Explained"],
        },
    ])

    # 格式化顯示
    compare_display = compare_steps.copy()
    compare_display["AIC"]              = compare_display["AIC"].map(lambda x: f"{x:,.2f}")
    compare_display["MAE"]              = compare_display["MAE"].map(lambda x: f"${x:,.2f}")
    compare_display["Deviance Explained"] = compare_display["Deviance Explained"].map(
        lambda x: f"{x*100:.4f}%"
    )
    return (compare_display,)


@app.cell
def _(df_model, fit_gamma_glm, numeric_cols, reduction_log):
    step_61_row = next(row for row in reduction_log if row["Step"] == 61)

    # 取出 85 個變數
    removed_vars = [
        row["Variable Removed"].split("  (p=")[0]
        for row in reduction_log
        if row["Step"] > 0 and row["Step"] <= 61
    ]

    chosen_preds = [p for p in numeric_cols if p not in removed_vars]

    # 重新配適給 Person 3 用
    res_final = fit_gamma_glm(chosen_preds, df_model)

    return chosen_preds, res_final, step_61_row


@app.cell
def _(alt, chosen_preds, np, pd, res_final):
    coef_s = res_final.params.drop("const", errors="ignore")
    ci_df  = res_final.conf_int().drop("const", errors="ignore")

    # x0, x1... 對應回原始變數名稱
    xname_map = {f"x{i}": chosen_preds[i] for i in range(len(chosen_preds))}

    coef_df = pd.DataFrame({
        "variable": [xname_map.get(n, n) for n in coef_s.index],
        "coef":     coef_s.values,
        "lower":    ci_df[0].values,
        "upper":    ci_df[1].values,
    })

    coef_df["pct_effect"] = (np.exp(coef_df["coef"])  - 1) * 100
    coef_df["pct_lower"]  = (np.exp(coef_df["lower"]) - 1) * 100
    coef_df["pct_upper"]  = (np.exp(coef_df["upper"]) - 1) * 100
    coef_df["direction"]  = coef_df["pct_effect"].apply(
        lambda x: "Positive" if x >= 0 else "Negative"
    )
    coef_df = coef_df.sort_values("pct_effect").reset_index(drop=True)

    bars = (
        alt.Chart(coef_df)
        .mark_bar()
        .encode(
            x=alt.X("pct_effect:Q",
                    title="% Change in sale_price per unit increase"),
            y=alt.Y("variable:N", sort=None, title=None),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Positive", "Negative"],
                    range=["#2E86AB", "#E07A5F"]
                ),
                legend=alt.Legend(title="Effect")
            ),
            tooltip=[
                "variable:N",
                alt.Tooltip("pct_effect:Q", format=".2f", title="% Effect"),
                alt.Tooltip("pct_lower:Q",  format=".2f", title="95% CI Lower"),
                alt.Tooltip("pct_upper:Q",  format=".2f", title="95% CI Upper"),
            ]
        )
    )

    errorbars = (
        alt.Chart(coef_df)
        .mark_errorbar()
        .encode(
            x=alt.X("pct_lower:Q", title=""),
            x2="pct_upper:Q",
            y=alt.Y("variable:N", sort=None)
        )
    )

    return (coef_df,)


@app.cell
def _(coef_df, pd):
    # ===========================================================
    # PERSON 2 — 係數影響表（|pct_effect| > 10%，由絕對值大到小）
    # ===========================================================

    coef_table = coef_df[["variable", "pct_effect", "pct_lower", "pct_upper"]].copy()

    # 只保留百分比效果絕對值 > 10 的變數，並依絕對值由大到小排序
    coef_table = (
        coef_table[coef_table["pct_effect"].abs() > 10]
        .assign(_abs_effect=lambda d: d["pct_effect"].abs())
        .sort_values("_abs_effect", ascending=False)
        .drop(columns="_abs_effect")
        .reset_index(drop=True)
    )

    # 格式化
    coef_table_display = pd.DataFrame({
        "Rank":         range(1, len(coef_table) + 1),
        "Variable":     coef_table["variable"],
        "% Effect":     coef_table["pct_effect"].map(lambda x: f"{x:+.2f}%"),
        "95% CI Lower": coef_table["pct_lower"].map(lambda x: f"{x:+.2f}%"),
        "95% CI Upper": coef_table["pct_upper"].map(lambda x: f"{x:+.2f}%"),
        "Direction":    coef_table["pct_effect"].map(
                            lambda x: "⬆ Price Up" if x > 0 else "⬇ Price Down"
                        ),
    })

    return


@app.cell
def _(housing, housing_encoded, pd, unordered_columns):
    target_dummies = [
        "zoning_FV",
        "zoning_RH",
        "zoning_RL",
        "zoning_RM",
        "garage_type_None",
        "neighborhood_StoneBr",
        "neighborhood_Crawfor",
        "neighborhood_NridgHt",
        "foundation_Stone",
        "garage_type_Attchd",
        "exterior_1_BrkComm",
        "building_type_Twnhs",
        "garage_type_Detchd",
        "neighborhood_MeadowV",
        "garage_type_Basment",
        "exterior_1_BrkFace",
    ]




    def find_references_by_dummy_names(
        dummy_names: list[str],
        df_before_dummies: pd.DataFrame,
        df_encoded: pd.DataFrame,
        unordered_cols: list[str],
    ) -> pd.DataFrame:
        """Map dummy variable names to their source column and dropped reference category."""
        # 先依原始欄位長度由長到短排序，避免前綴誤判
        cols_sorted = sorted(unordered_cols, key=len, reverse=True)

        # 計算每個原始欄位被 drop_first=True 移除的基準類別
        ref_by_col = {}
        for col in cols_sorted:
            raw_cats = sorted(
                df_before_dummies[col].dropna().unique(),
                key=lambda x: (str(type(x)), str(x)),
            )
            prefix = f"{col}_"
            kept_cats = {
                c[len(prefix) :]
                for c in df_encoded.columns
                if c.startswith(prefix)
            }
            dropped = [c for c in raw_cats if str(c) not in kept_cats]
            ref_by_col[col] = dropped[0] if dropped else None

        rows = []
        for name in dummy_names:
            matched_col = next(
                (col for col in cols_sorted if name.startswith(f"{col}_")),
                None,
            )
            if matched_col is not None:
                cat_value = name[len(matched_col) + 1 :]
                ref_value = ref_by_col.get(matched_col)
                note = f"{cat_value} vs. {ref_value} (reference)"
            else:
                cat_value = name
                ref_value = None
                note = "No matching unordered column prefix"

            rows.append(
                {
                    "dummy_variable": name,
                    "source_column": matched_col,
                    "category": cat_value,
                    "reference_category": ref_value,
                    "comparison": note,
                }
            )

        return pd.DataFrame(rows)


    ref_summary_df = find_references_by_dummy_names(
        dummy_names=target_dummies,
        df_before_dummies=housing,  # 替換為 pd.get_dummies 前的 DataFrame
        df_encoded=housing_encoded,
        unordered_cols=unordered_columns,
    )


@app.cell
def _(chosen_preds, coef_df, df_model, np, pd):
    # ===========================================================
    # Numerical vs Dummy Variables — Coefficient Effects
    # ===========================================================

    # Identify dummy variables (only 0/1)
    dummy_vars = [
        col for col in chosen_preds
        if df_model[col].dropna().isin([0, 1]).all()
    ]
    numeric_vars = [col for col in chosen_preds if col not in dummy_vars]

    # Split coef_df
    coef_dummy   = coef_df[coef_df["variable"].isin(dummy_vars)].copy()
    coef_numeric = coef_df[coef_df["variable"].isin(numeric_vars)].copy()

    # Add standard deviation effect for numeric variables
    coef_numeric["std"]         = coef_numeric["variable"].map(
        lambda v: df_model[v].std() if v in df_model.columns else np.nan
    )
    coef_numeric["pct_per_std"] = coef_numeric["pct_effect"] * coef_numeric["std"]

    # Filter: Dummy |effect| > 10%
    coef_dummy_filtered = coef_dummy[
        coef_dummy["pct_effect"].abs() >= 10
    ].sort_values("pct_effect", ascending=False).reset_index(drop=True)

    # Filter: Numeric |1-std effect| > 1.25%
    coef_numeric_filtered = coef_numeric[
        coef_numeric["pct_per_std"].abs() >= 1.25
    ].sort_values("pct_per_std", ascending=False).reset_index(drop=True)

    # Format Dummy table
    dummy_display = pd.DataFrame({
        "Variable":  coef_dummy_filtered["variable"],
        "% Effect":  coef_dummy_filtered["pct_effect"].map(lambda x: f"{x:+.2f}%"),
        "Direction": coef_dummy_filtered["pct_effect"].map(
                         lambda x: "⬆ Price Up" if x > 0 else "⬇ Price Down"
                     ),
    })

    # Format Numeric table
    numeric_display = pd.DataFrame({
        "Variable":           coef_numeric_filtered["variable"],
        "% Effect per 1unit": coef_numeric_filtered["pct_effect"].map(lambda x: f"{x:+.4f}%"),
        "1 Std Change":       coef_numeric_filtered["std"].map(lambda x: f"{x:,.1f}"),
        "% Effect per 1std":  coef_numeric_filtered["pct_per_std"].map(lambda x: f"{x:+.2f}%"),
        "Direction":          coef_numeric_filtered["pct_per_std"].map(
                                  lambda x: "⬆ Price Up" if x > 0 else "⬇ Price Down"
                              ),
    })

    return (
        coef_dummy,
        coef_dummy_filtered,
        coef_numeric,
        coef_numeric_filtered,
        dummy_display,
        numeric_display,
    )


@app.cell
def _(alt, coef_dummy):
    # ===========================================================
    # 圖一：Dummy 變數係數圖
    # ===========================================================

    coef_dummy_sorted = coef_dummy.sort_values("pct_effect").reset_index(drop=True)

    bars_dummy = (
        alt.Chart(coef_dummy_sorted)
        .mark_bar()
        .encode(
            x=alt.X("pct_effect:Q",
                    title="% Change in sale_price (0 → 1)"),
            y=alt.Y("variable:N", sort=None, title=None),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Positive", "Negative"],
                    range=["#2E86AB", "#E07A5F"]
                ),
                legend=alt.Legend(title="Effect")
            ),
            tooltip=[
                "variable:N",
                alt.Tooltip("pct_effect:Q", format=".2f", title="% Effect"),
                alt.Tooltip("pct_lower:Q",  format=".2f", title="95% CI Lower"),
                alt.Tooltip("pct_upper:Q",  format=".2f", title="95% CI Upper"),
            ]
        )
    )

    errorbars_dummy = (
        alt.Chart(coef_dummy_sorted)
        .mark_errorbar()
        .encode(
            x=alt.X("pct_lower:Q", title=""),
            x2="pct_upper:Q",
            y=alt.Y("variable:N", sort=None)
        )
    )

    return


@app.cell
def _(alt, coef_numeric):
    # ===========================================================
    # 圖二：數值變數係數圖（用 1 個標準差的影響）
    # ===========================================================

    coef_numeric_sorted = coef_numeric.sort_values("pct_per_std").reset_index(drop=True)
    coef_numeric_sorted["direction_std"] = coef_numeric_sorted["pct_per_std"].apply(
        lambda x: "Positive" if x >= 0 else "Negative"
    )
    coef_numeric_sorted["pct_per_std_lower"] = coef_numeric_sorted["pct_lower"] * coef_numeric_sorted["std"]
    coef_numeric_sorted["pct_per_std_upper"] = coef_numeric_sorted["pct_upper"] * coef_numeric_sorted["std"]

    bars_numeric = (
        alt.Chart(coef_numeric_sorted)
        .mark_bar()
        .encode(
            x=alt.X("pct_per_std:Q",
                    title="% Change in sale_price per 1 Standard Deviation"),
            y=alt.Y("variable:N", sort=None, title=None),
            color=alt.Color(
                "direction_std:N",
                scale=alt.Scale(
                    domain=["Positive", "Negative"],
                    range=["#2E86AB", "#E07A5F"]
                ),
                legend=alt.Legend(title="Effect")
            ),
            tooltip=[
                "variable:N",
                alt.Tooltip("pct_per_std:Q",   format=".2f", title="% Effect (1 std)"),
                alt.Tooltip("std:Q",            format=".1f", title="1 Std ="),
                alt.Tooltip("pct_effect:Q",     format=".4f", title="% Effect (1 unit)"),
            ]
        )
    )

    errorbars_numeric = (
        alt.Chart(coef_numeric_sorted)
        .mark_errorbar()
        .encode(
            x=alt.X("pct_per_std_lower:Q", title=""),
            x2="pct_per_std_upper:Q",
            y=alt.Y("variable:N", sort=None)
        )
    )

    return


@app.cell
def _(chosen_preds, df_model, housing, pd, res_final, sm):
    # ===========================================================
    # PERSON 3 — STEP 0: 準備預測結果
    # ===========================================================

    # 建立預測用 X
    X_final = sm.add_constant(
        df_model[chosen_preds].astype(float).rename(
            columns={chosen_preds[i]: f"x{i}" for i in range(len(chosen_preds))}
        ),
        has_constant="add"
    )

    # 預測值與殘差
    df_results = df_model[["sale_price"] + chosen_preds].copy()
    df_results["predicted"]      = res_final.predict(X_final).values
    df_results["residual"]       = df_results["sale_price"] - df_results["predicted"]
    df_results["residual_pct"]   = df_results["residual"] / df_results["sale_price"] * 100
    df_results["abs_error"]      = df_results["residual"].abs()

    # 加入 neighborhood 和 sale_condition（從原始資料）
    df_results["neighborhood"]   = housing["neighborhood"].values
    df_results["sale_condition"] = housing["sale_condition"].values

    # 加入價格區間
    df_results["price_range"] = pd.cut(
        df_results["sale_price"],
        bins=[0, 100000, 150000, 200000, 250000, 300000, 999999],
        labels=["<$100k", "$100-150k", "$150-200k", "$200-250k", "$250-300k", ">$300k"]
    )

    return (df_results,)


@app.cell
def _(alt, df_results, pd):
    # ===========================================================
    # PERSON 3 — TASK 2A: 殘差分布
    # ===========================================================

    residual_hist = (
        alt.Chart(df_results)
        .mark_bar(color="#2E86AB", opacity=0.8)
        .encode(
            x=alt.X("residual:Q",
                    bin=alt.Bin(maxbins=50),
                    title="Residual (Actual − Predicted, USD)"),
            y=alt.Y("count():Q", title="Number of Houses"),
            tooltip=[
                alt.Tooltip("residual:Q", bin=alt.Bin(maxbins=50), title="Residual range"),
                alt.Tooltip("count():Q",  title="Count")
            ]
        )
    )

    zero_line = (
        alt.Chart(pd.DataFrame({"x": [0]}))
        .mark_rule(color="#E07A5F", strokeDash=[5, 3], strokeWidth=2)
        .encode(x="x:Q")
    )

    return residual_hist, zero_line


@app.cell
def _(alt, df_results, pd):
    # ===========================================================
    # PERSON 3 — TASK 2B: 殘差 vs 預測價格
    # ===========================================================

    resid_vs_pred = (
        alt.Chart(df_results)
        .mark_circle(opacity=0.4, size=30, color="#2E86AB")
        .encode(
            x=alt.X("predicted:Q",
                    title="Predicted Sale Price (USD)",
                    axis=alt.Axis(format="$,.0f")),
            y=alt.Y("residual:Q",
                    title="Residual (Actual − Predicted, USD)",
                    axis=alt.Axis(format="$,.0f")),
            tooltip=[
                alt.Tooltip("sale_price:Q",  format="$,.0f", title="Actual"),
                alt.Tooltip("predicted:Q",   format="$,.0f", title="Predicted"),
                alt.Tooltip("residual:Q",    format="$,.0f", title="Residual"),
                alt.Tooltip("neighborhood:N",title="Neighbourhood"),
            ]
        )
    )

    zero_line_h = (
        alt.Chart(pd.DataFrame({"y": [0]}))
        .mark_rule(color="#E07A5F", strokeDash=[5, 3], strokeWidth=1.5)
        .encode(y="y:Q")
    )
    return resid_vs_pred, zero_line_h


@app.cell
def _(alt, df_results, pd):
    # ===========================================================
    # PERSON 3 — TASK 2C: 實際 vs 預測價格
    # ===========================================================

    actual_vs_pred = (
        alt.Chart(df_results)
        .mark_circle(opacity=0.4, size=30, color="#3BB273")
        .encode(
            x=alt.X("predicted:Q",
                    title="Predicted Sale Price (USD)",
                    axis=alt.Axis(format="$,.0f")),
            y=alt.Y("sale_price:Q",
                    title="Actual Sale Price (USD)",
                    axis=alt.Axis(format="$,.0f")),
            tooltip=[
                alt.Tooltip("sale_price:Q",  format="$,.0f", title="Actual"),
                alt.Tooltip("predicted:Q",   format="$,.0f", title="Predicted"),
                alt.Tooltip("residual:Q",    format="$,.0f", title="Residual"),
                alt.Tooltip("neighborhood:N",title="Neighbourhood"),
            ]
        )
    )

    # 45度線（完美預測線）
    min_val = float(df_results[["sale_price","predicted"]].min().min())
    max_val = float(df_results[["sale_price","predicted"]].max().max())

    perfect_line = (
        alt.Chart(pd.DataFrame({"x": [min_val], "x2": [max_val],
                                "y": [min_val], "y2": [max_val]}))
        .mark_line(color="#E07A5F", strokeDash=[5, 3], strokeWidth=1.5)
        .encode(
            x="x:Q", y="y:Q",
            x2="x2:Q", y2="y2:Q"
        )
    )

    return actual_vs_pred, perfect_line


@app.cell
def _(alt, df_results):
    # ===========================================================
    # PERSON 3 — TASK 3A: 誤差比較 — 社區
    # ===========================================================

    neigh_error = (
        df_results.groupby("neighborhood")["abs_error"]
        .agg(["mean", "median", "count"])
        .reset_index()
        .rename(columns={"mean": "MAE", "median": "Median AE", "count": "N"})
        .sort_values("MAE", ascending=False)
    )

    chart_neigh = (
        alt.Chart(neigh_error)
        .mark_bar(color="#2E86AB")
        .encode(
            x=alt.X("MAE:Q", title="Mean Absolute Error (USD)",
                    axis=alt.Axis(format="$,.0f")),
            y=alt.Y("neighborhood:N", sort="-x", title="Neighbourhood"),
            tooltip=[
                "neighborhood:N",
                alt.Tooltip("MAE:Q",       format="$,.0f", title="MAE"),
                alt.Tooltip("Median AE:Q", format="$,.0f", title="Median AE"),
                alt.Tooltip("N:Q",                         title="# Houses"),
            ]
        )
        .properties(
            title="Prediction Error by Neighbourhood",
            width=600, height=450
        )
    )

    return (chart_neigh,)


@app.cell
def _(alt, df_results):
    # ===========================================================
    # PERSON 3 — TASK 3B: 誤差比較 — 銷售條件
    # ===========================================================

    cond_error = (
        df_results.groupby("sale_condition")["abs_error"]
        .agg(["mean", "median", "count"])
        .reset_index()
        .rename(columns={"mean": "MAE", "median": "Median AE", "count": "N"})
        .sort_values("MAE", ascending=False)
    )

    chart_cond = (
        alt.Chart(cond_error)
        .mark_bar(color="#9B5DE5")
        .encode(
            x=alt.X("MAE:Q", title="Mean Absolute Error (USD)",
                    axis=alt.Axis(format="$,.0f")),
            y=alt.Y("sale_condition:N", sort="-x", title="Sale Condition"),
            tooltip=[
                "sale_condition:N",
                alt.Tooltip("MAE:Q",       format="$,.0f", title="MAE"),
                alt.Tooltip("Median AE:Q", format="$,.0f", title="Median AE"),
                alt.Tooltip("N:Q",                         title="# Houses"),
            ]
        )
        .properties(
            title="Prediction Error by Sale Condition",
            width=600, height=250
        )
    )

    return (chart_cond,)


@app.cell
def _(alt, df_results):
    # ===========================================================
    # PERSON 3 — TASK 3C: 誤差比較 — 價格區間
    # ===========================================================

    price_error = (
        df_results.groupby("price_range", observed=True)["abs_error"]
        .agg(["mean", "median", "count"])
        .reset_index()
        .rename(columns={"mean": "MAE", "median": "Median AE", "count": "N"})
    )

    chart_price = (
        alt.Chart(price_error)
        .mark_bar(color="#2c1ea8")
        .encode(
            x=alt.X("price_range:N", title="Price Range",
                    sort=["<$100k","$100-150k","$150-200k",
                          "$200-250k","$250-300k",">$300k"]),
            y=alt.Y("MAE:Q", title="Mean Absolute Error (USD)",
                    axis=alt.Axis(format="$,.0f")),
            tooltip=[
                "price_range:N",
                alt.Tooltip("MAE:Q",       format="$,.0f", title="MAE"),
                alt.Tooltip("Median AE:Q", format="$,.0f", title="Median AE"),
                alt.Tooltip("N:Q",                         title="# Houses"),
            ]
        )
        .properties(
            title="Prediction Error by Price Range",
            width=600, height=300
        )
    )
    return (chart_price,)


@app.cell
def _(df_results, pd):
    # ===========================================================
    # PERSON 3 — TASK 4: 預測誤差最大的房子
    # ===========================================================

    top_errors = (
        df_results.nlargest(10, "abs_error")
        [["sale_price", "predicted", "residual",
          "residual_pct", "neighborhood", "sale_condition"]]
        .reset_index()
        .rename(columns={"index": "House ID"})
    )

    top_errors_display = pd.DataFrame({
        "House ID":       top_errors["House ID"],
        "Actual Price":   top_errors["sale_price"].map(lambda x: f"${x:,.0f}"),
        "Predicted":      top_errors["predicted"].map(lambda x: f"${x:,.0f}"),
        "Residual":       top_errors["residual"].map(lambda x: f"${x:+,.0f}"),
        "Error %":        top_errors["residual_pct"].map(lambda x: f"{x:+.1f}%"),
        "Neighbourhood":  top_errors["neighborhood"],
        "Sale Condition": top_errors["sale_condition"],
    })

    return (top_errors_display,)


@app.cell
def _(chosen_preds, df_model, fit_gamma_glm, np, pd, sm, step_61_row):
    # ===========================================================
    # PERSON 3 — TASK 5: 移除 House 1298 和 523
    # ===========================================================

    houses_to_remove = [1298, 523]

    df_clean   = df_model[~df_model.index.isin(houses_to_remove)].reset_index(drop=True)
    n_removed  = len(df_model) - len(df_clean)

    res_clean  = fit_gamma_glm(chosen_preds, df_clean)

    X_clean    = sm.add_constant(
        df_clean[chosen_preds].astype(float).rename(
            columns={chosen_preds[i]: f"x{i}" for i in range(len(chosen_preds))}
        ),
        has_constant="add"
    )
    y_clean    = df_clean["sale_price"].astype(float)
    yhat_clean = res_clean.predict(X_clean)

    mae_clean    = float(np.mean(np.abs(y_clean - yhat_clean)))
    devexp_clean = 1 - res_clean.deviance / res_clean.null_deviance

    mae_original    = step_61_row["MAE"]
    aic_original    = step_61_row["AIC"]
    devexp_original = step_61_row["Deviance Explained"] * 100

    compare_outlier_display = pd.DataFrame({
        "Model":               ["With Outliers (original)", "Without House 1298 & 523"],
        "N":                   [len(df_model),               len(df_clean)],
        "AIC":                 [f"{aic_original:,.2f}",      f"{res_clean.aic:,.2f}"],
        "MAE":                 [f"${mae_original:,.2f}",     f"${mae_clean:,.2f}"],
        "Deviance Explained":  [f"{devexp_original:.4f}%",   f"{devexp_clean*100:.4f}%"],
    })

    # ← 存成新變數，給 Task 6 用
    df_new      = df_clean       # 移除後的資料集
    res_final_new = res_clean    # 移除後的模型

    return compare_outlier_display, houses_to_remove


@app.cell
def _(fit_gamma_glm, houses_to_remove, housing, housing_encoded, np, pd, sm):
    # ===========================================================
    # PERSON 3 — TASK 6: 簡化模型配適（用 df_new）
    # ===========================================================

    valuation_numeric = [
        "living_area",
        "overall_quality",
        "year_built",
        "overall_condition",
        "garage_cars",
        "garage_quality",
        "functional",
        "basement_full_baths",
    ]

    # 數值變數從 housing_encoded 取，類別變數從 housing 取
    # 但要排除 House 1298 和 523
    keep_index = [i for i in housing_encoded.index if i not in houses_to_remove]

    df_val_new = pd.concat([
        housing_encoded.loc[keep_index, valuation_numeric + ["sale_price"]].reset_index(drop=True),
        housing.loc[keep_index, ["zoning", "garage_type"]].reset_index(drop=True),
    ], axis=1).dropna().copy()

    df_val_new_encoded = pd.get_dummies(
        df_val_new,
        columns=["zoning", "garage_type"],
        drop_first=True,
        dtype=int
    )

    val_new_preds = [c for c in df_val_new_encoded.columns if c != "sale_price"]

    # 配適簡化模型（用移除後的資料）
    res_val_new = fit_gamma_glm(val_new_preds, df_val_new_encoded)

    X_val_new    = sm.add_constant(
        df_val_new_encoded[val_new_preds].astype(float).rename(
            columns={val_new_preds[i]: f"x{i}" for i in range(len(val_new_preds))}
        ),
        has_constant="add"
    )
    y_val_new    = df_val_new_encoded["sale_price"].astype(float)
    yhat_val_new = res_val_new.predict(X_val_new)
    mae_val_new  = float(np.mean(np.abs(y_val_new - yhat_val_new)))
    dev_val_new  = 1 - res_val_new.deviance / res_val_new.null_deviance

    return dev_val_new, df_val_new, mae_val_new, res_val_new, val_new_preds


@app.cell
def _(df_val_new, housing, mo):
    # ===========================================================
    # PERSON 3 — TASK 6: 估值工具介面
    # ===========================================================

    _zoning_options = sorted(housing["zoning"].dropna().unique().tolist())
    _garage_options = sorted(housing["garage_type"].dropna().unique().tolist())

    def _get_range(col):
        return int(df_val_new[col].min()), int(df_val_new[col].max())

    def _get_median(col):
        return int(df_val_new[col].median())

    living_area_input = mo.ui.slider(
        start=_get_range("living_area")[0],
        stop=_get_range("living_area")[1],
        value=_get_median("living_area"),
        step=50, label="Living Area (sq ft)"
    )
    overall_quality_input = mo.ui.slider(
        start=1, stop=10,
        value=_get_median("overall_quality"),
        step=1, label="Overall Quality (1–10)"
    )
    year_built_input = mo.ui.slider(
        start=_get_range("year_built")[0],
        stop=_get_range("year_built")[1],
        value=_get_median("year_built"),
        step=1, label="Year Built"
    )
    overall_condition_input = mo.ui.slider(
        start=1, stop=9,
        value=_get_median("overall_condition"),
        step=1, label="Overall Condition (1–9)"
    )
    garage_cars_input = mo.ui.slider(
        start=0, stop=4,
        value=_get_median("garage_cars"),
        step=1, label="Garage Capacity (cars)"
    )
    garage_quality_input = mo.ui.slider(
        start=0, stop=5,
        value=_get_median("garage_quality"),
        step=1, label="Garage Quality (0=None, 5=Excellent)"
    )
    functional_input = mo.ui.slider(
        start=1, stop=7,
        value=_get_median("functional"),
        step=1, label="Functionality (1=Severe, 7=Typical)"
    )
    basement_baths_input = mo.ui.slider(
        start=0, stop=3,
        value=0,
        step=1, label="Basement Full Bathrooms"
    )
    zoning_input = mo.ui.dropdown(
        options=_zoning_options,
        value="RL", label="Zoning"
    )
    garage_type_input = mo.ui.dropdown(
        options=_garage_options,
        value="Attchd", label="Garage Type"
    )

    return (
        basement_baths_input,
        functional_input,
        garage_cars_input,
        garage_quality_input,
        garage_type_input,
        living_area_input,
        overall_condition_input,
        overall_quality_input,
        year_built_input,
        zoning_input,
    )


@app.cell
def _(
    basement_baths_input,
    functional_input,
    garage_cars_input,
    garage_quality_input,
    garage_type_input,
    living_area_input,
    overall_condition_input,
    overall_quality_input,
    pd,
    res_val_new,
    sm,
    val_new_preds,
    year_built_input,
    zoning_input,
):
    # ===========================================================
    # PERSON 3 — TASK 6: 預測結果
    # ===========================================================

    input_dict = {
        "living_area":         living_area_input.value,
        "overall_quality":     overall_quality_input.value,
        "year_built":          year_built_input.value,
        "overall_condition":   overall_condition_input.value,
        "garage_cars":         garage_cars_input.value,
        "garage_quality":      garage_quality_input.value,
        "functional":          functional_input.value,
        "basement_full_baths": basement_baths_input.value,
        "zoning":              zoning_input.value,
        "garage_type":         garage_type_input.value,
    }

    input_df = pd.DataFrame([input_dict])

    input_encoded = pd.get_dummies(
        input_df,
        columns=["zoning", "garage_type"],
        dtype=int
    )

    for col in val_new_preds:
        if col not in input_encoded.columns:
            input_encoded[col] = 0

    input_encoded = input_encoded[val_new_preds]

    X_input_new = sm.add_constant(
        input_encoded.astype(float).rename(
            columns={val_new_preds[i]: f"x{i}" for i in range(len(val_new_preds))}
        ),
        has_constant="add"
    )

    predicted_price_new = float(res_val_new.predict(X_input_new).iloc[0])
    ci_low_new  = predicted_price_new * 0.85
    ci_high_new = predicted_price_new * 1.15

    return ci_high_new, ci_low_new, predicted_price_new


@app.cell
def _(
    actual_vs_pred,
    alt,
    basement_baths_input,
    chart_cond,
    chart_neigh,
    chart_price,
    ci_high_new,
    ci_low_new,
    coef_dummy_filtered,
    coef_numeric_filtered,
    compare_display,
    compare_outlier_display,
    dev_line,
    dev_val_new,
    dummy_display,
    functional_input,
    garage_cars_input,
    garage_quality_input,
    garage_type_input,
    living_area_input,
    mae_line,
    mae_val_new,
    min_aic_line,
    missing,
    mo,
    numeric_display,
    overall_condition_input,
    overall_quality_input,
    pd,
    perfect_line,
    predicted_price_new,
    price_hist,
    redundant_columns,
    res_val_new,
    resid_vs_pred,
    residual_hist,
    step_61_row,
    step_line,
    top_errors_display,
    val_new_preds,
    vif_numeric,
    year_built_input,
    zero_line,
    zero_line_h,
    zoning_input,
):
    redundant_columns_table1 = pd.DataFrame({
        "Column Removed": redundant_columns,
        "Reason": ["Component of living_area total"] * 3 +
                  ["Component of basement_area total"] * 3 +
                  ["Duplicate exterior category"] +
                  ["Duplicates building_type information"] * len([
                      col for col in redundant_columns
                      if col.startswith("dwelling_class_")
                  ])
    })

    CHART_W = 420
    CHART_H = 320
    MS_W = "container"   


    BLUE = "#2E86AB"
    DARK = "#1F4E79"
    GRAY = "#7A8793"


    SAGE = "#8EA58C"

    def _note(text):
        return mo.callout(mo.md(text), kind="neutral")


    def _divider():
        return mo.md("---")


    def _usd(x):
        return f"${x:,.0f}"


    def _recolor(chart, color):
    
        try:
            return chart.encode(color=alt.value(color))
        except Exception:
            return chart


    def _small_table(df, page_size=10):
    
        try:
            return mo.ui.table(
                df,
                selection=None,
                show_column_summaries=False,
                show_download=False,
                page_size=page_size,
            )
        except TypeError:  
            return mo.ui.table(df, selection=None, page_size=page_size)



    _price_hist   = _recolor(price_hist, BLUE)          
    _chart_neigh  = _recolor(chart_neigh, SAGE)         
    _chart_cond   = _recolor(chart_cond, SAGE)          # Error by Sale Condition
    _chart_price  = _recolor(chart_price, SAGE)         # Error by Price Range
    _actual_pts   = _recolor(actual_vs_pred, BLUE)
    _perfect_line = _recolor(perfect_line, DARK)
    _zero_line    = _recolor(zero_line, DARK)
    _zero_line_h  = _recolor(zero_line_h, DARK)



    _inputs_features = mo.vstack([
        mo.md("### Property Features"),
        living_area_input,
        overall_quality_input,
        year_built_input,
        overall_condition_input,
        basement_baths_input,
    ], gap=1)

    _inputs_garage = mo.vstack([
        mo.md("### Garage & Location"),
        garage_cars_input,
        garage_quality_input,
        functional_input,
        zoning_input,
        garage_type_input,
    ], gap=1)

    _result_panel = mo.vstack([
        mo.md("### Estimated Sale Price"),
        mo.stat(value=_usd(predicted_price_new), label="Estimated Price", bordered=True),
        mo.hstack([
            mo.stat(value=_usd(ci_low_new),  label="Lower Estimate", bordered=True),
            mo.stat(value=_usd(ci_high_new), label="Upper Estimate", bordered=True),
        ], gap=1),
    ], gap=1)

    _input_summary = mo.md(f"""
    ### Input Summary

    | Living Area | Overall Quality | Year Built | Overall Condition | Garage Capacity | Garage Quality | Functionality | Basement Full Baths | Zoning | Garage Type |
    |:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
    | {living_area_input.value:,} sq ft | {overall_quality_input.value}/10 | {year_built_input.value} | {overall_condition_input.value}/9 | {garage_cars_input.value} cars | {garage_quality_input.value}/5 | {functional_input.value}/7 | {basement_baths_input.value} | {zoning_input.value} | {garage_type_input.value} |
    """)

    page_2 = mo.vstack([
        mo.md("# Ames Housing Price Analysis"),
        mo.md("**Group 2** · Members: Eshal Subaida Nazar · Vrundavati Patel · Ko-Hsin Lo"),
        _divider(),
        mo.md("## House Valuation Tool"),
        _note("Gamma GLM · Trained on 1,458 houses (House 1298 & 523 removed) · 10 key inputs"),
        _divider(),
        mo.hstack(
            [_inputs_features, _inputs_garage, _result_panel],
            widths=[1, 1, 1.2], align="start", gap=2,
        ),
        _divider(),
        _input_summary,
    ], gap=1.5)


    # ── PAGE 3: Data Preparation ──────────────────────────────
    page_3 = mo.vstack([
        mo.md("# Data Preparation"),
        _divider(),

   
        mo.hstack([
            mo.vstack([
                mo.md("## Missing Values"),
                mo.ui.altair_chart(
                    alt.Chart(missing).mark_bar(color=BLUE).encode(
                        x=alt.X("missing:Q", title="Number of Houses with NaN"),
                        y=alt.Y("column:N", sort="-x", title=None),
                        tooltip=["column", "missing"],
                    ).properties(
                        title="Missing Values per Column",
                        width=CHART_W,
                        height=max(CHART_H, len(missing) * 20),
                    )
                ),
            ]),
            mo.vstack([
                mo.md("## Sale Price Distribution"),
                mo.ui.altair_chart(
                    _price_hist.properties(width=CHART_W, height=CHART_H)
                ),
            ]),
        ], widths="equal", align="start", gap=2),

        _divider(),

 
        mo.hstack([
            mo.vstack([
                mo.md("## Redundant Columns Removed"),
                _small_table(redundant_columns_table1),
            ]),
            mo.vstack([
                mo.md("## VIF — Numerical Variables Only"),
                _small_table(vif_numeric),
            ]),
        ], wrap=True, justify="start", align="start", gap=2),
    ], gap=1.5)


    # ── PAGE 4: Model Selection ───────────────────────────────
    page_4 = mo.vstack([
        mo.md("# Model Selection — Backward Elimination"),
        _divider(),

        mo.hstack([
            mo.ui.altair_chart(
                (step_line + min_aic_line).properties(
                    title="AIC at Each Elimination Step",
                    width=MS_W, height=CHART_H)
            ),
            mo.ui.altair_chart(
                mae_line.properties(
                    title="MAE at Each Elimination Step",
                    width=MS_W, height=CHART_H)
            ),
            mo.ui.altair_chart(
                dev_line.properties(
                    title="Deviance Explained at Each Step",
                    width=MS_W, height=CHART_H)
            ),
        ], widths="equal", align="start", gap=2),

        _divider(),

 
        mo.md("## Step 50 vs Step 61 — Model Comparison"),
        mo.hstack([
            _small_table(compare_display, page_size=5),
            _note("Step 61 selected: lower AIC with negligible loss in MAE "
                  "and Deviance Explained"),
        ], wrap=True, justify="start", align="start", gap=2),
    ], gap=1.5)



    page_5 = mo.vstack([
        mo.md("# Factors Affecting Sale Price"),

        mo.callout(mo.md("""
    **Reference Categories**

    **Zoning** — `C (all)` · **Garage Type** — `2Types` *(only 6 obs; estimates may be unstable)* ·
    **Neighbourhood** — `Blmngtn` · **Foundation** — `BrkTil` ·
    **Exterior Material** — `AsbShng` · **Building Type** — `1Fam`
    """), kind="info"),

        _divider(),
        mo.hstack([
            mo.vstack([
                mo.md(f"## Numerical Variables ({len(coef_numeric_filtered)} shown)"),
                _note("Effect per 1 standard deviation increase"),
                _small_table(numeric_display),
            ], gap=1),
            mo.vstack([
                mo.md(f"## Dummy Variables ({len(coef_dummy_filtered)} shown)"),
                _note("Effect of switching from reference category"),
                _small_table(dummy_display),
            ], gap=1),
        ], wrap=True, justify="start", align="start", gap=2),
    ], gap=1.5)



    page_6 = mo.vstack([
        mo.md("# Residual Diagnostics"),
        _note("Assessing model fit and identifying where predictions are weakest"),
        _divider(),

        mo.hstack([
            mo.ui.altair_chart(
                (residual_hist + _zero_line).properties(
                    title="Residual Distribution",
                    width=CHART_W, height=CHART_H)
            ),
            mo.ui.altair_chart(
                (resid_vs_pred + _zero_line_h).properties(
                    title="Residuals vs Predicted Sale Price",
                    width=CHART_W, height=CHART_H)
            ),
        ], widths="equal", align="start", gap=2),

        _divider(),
        mo.ui.altair_chart(
            (_actual_pts + _perfect_line).properties(
                title="Actual vs Predicted Sale Price  (line = perfect prediction)",
                width=CHART_W * 2 + 20, height=CHART_H)
        ),

        _divider(),
        mo.md("## Prediction Error by Group"),
        mo.hstack([
       
            mo.ui.altair_chart(
                _chart_neigh.properties(
                    title="Error by Neighbourhood",
                    width=CHART_W, height=CHART_H * 2 + 90)
            ),
            mo.vstack([
                mo.ui.altair_chart(
                    _chart_cond.properties(
                        title="Error by Sale Condition",
                        width=CHART_W, height=CHART_H)
                ),
                mo.ui.altair_chart(
                    _chart_price.properties(
                        title="Error by Price Range",
                        width=CHART_W, height=CHART_H)
                ),
            ], gap=1.5),
        ], widths="equal", align="start", gap=2),
    ], gap=1.5)



    page_7 = mo.vstack([
        mo.md("# Outlier Investigation & Model Update"),
        _divider(),

        mo.md(f"## Top {len(top_errors_display)} Largest Prediction Errors"),
        _note("House 1298 and 523 show extreme errors — both are Partial sales "
              "in Edwards at non-market prices"),
        mo.ui.table(top_errors_display),

        _divider(),
        mo.md("## Impact of Removing House 1298 & 523"),
        mo.ui.table(compare_outlier_display),

        _divider(),
        mo.md("## Simplified vs Full Model"),
        mo.md(f"""
    | Metric | Simplified | Full (Step 61) |
    |:---|---:|---:|
    | **# Predictors** | {len(val_new_preds)} | 85 |
    | **AIC** | {res_val_new.aic:,.2f} | {step_61_row['AIC']:,.2f} |
    | **MAE** | ${mae_val_new:,.2f} | ${step_61_row['MAE']:,.2f} |
    | **Deviance Explained** | {dev_val_new*100:.2f}% | {step_61_row['Deviance Explained']*100:.2f}% |
    """),
    ], gap=1.5)



    page_8 = mo.vstack([
        mo.md(r"""
    # When should we NOT trust this model?

    **Error patterns across neighbourhoods, sale conditions, and price tiers:**

    - **By sale condition**: **Partial** sales (new builds under construction) have the highest error (**MAE ~\$35,000**) because contract prices do not reflect completed market value.
    - **By price tier**: Homes **above \$300,000** have high error (**MAE ~\$34,000**) due to sparse samples and unique luxury features.
    - **By neighbourhood**: **StoneBr, NridgHt, and NoRidge** show high errors (**MAE ~\$26,000–\$28,000**) due to high prices and wide variance; **Edwards** (**MAE ~\$24,000**) is pulled up by two extreme outlier sales.
    - **Family or abnormal sales**: Non-arm's-length transactions may not reflect true market value.

    **Top 20 highest-error cases — two critical outliers to exclude:**

    - **House 1298** (Edwards, Partial): actual **\$160,000** vs. predicted **\$915,121** (**-472%** error)
    - **House 523** (Edwards, Partial): actual **\$184,750** vs. predicted **\$657,242** (**-256%** error)

    Both are Edwards `Partial` sales recorded far below market value; removing them improves MAE by roughly **\$1,000**.

    **Most reliable domain:**

    > Standard arm's-length residential sales priced between **\$100,000 and \$250,000**
    > in typical Ames neighbourhoods.

    ---

    ## Limitations & Valuation Tool

    - **Multicollinearity / High VIF**: Some high-VIF variables were initially kept for backward elimination screening. While trimming from 146 to 85 predictors greatly reduces redundancy, collinearity among structurally related variables still warrants caution when interpreting individual coefficients.
    - **Valuation Tool**: The interactive tool on the first page uses a **simplified 10-variable model** trained on **1,458 houses** (after removing Houses 1298 and 523) for quick estimates — not a substitute for a full property inspection.
    """),
    ], gap=1.5)
    return page_2, page_3, page_4, page_5, page_6, page_7, page_8


@app.cell
def _(mo, page_2, page_3, page_4, page_5, page_6, page_7, page_8):
    tabs = mo.ui.tabs({
    
        "Valuation Tool":        page_2,
        "Data Preparation":      page_3,
        "Model Selection":       page_4,
        "Coefficient Effects":   page_5,
        "Residual Diagnostics":  page_6,
        "Outliers & Update":     page_7,
        "Limitations": page_8
    })

    tabs


if __name__ == "__main__":
    app.run()
