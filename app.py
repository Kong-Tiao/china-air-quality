"""
中国重点城市空气质量分析平台
聚焦北京、上海、广州、深圳、成都五城深度对比
"数"说呼吸——基于多源数据融合的中国城市空气质量时空演变与归因分析

数据来源：Kaggle - Air Pollution in China (2015-2025)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# ---------- 页面配置 ----------
st.set_page_config(
    page_title="中国重点城市空气质量分析平台",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🌿 “数”说呼吸——中国重点城市空气质量深度对比")
st.caption("📊 聚焦北京 · 上海 · 广州 · 深圳 · 成都 | 基于 Air Pollution in China (2015-2025) 数据集")

# ---------- 核心城市列表 ----------
CORE_CITIES = ['Beijing', 'Shanghai', 'Guangzhou', 'Shenzhen', 'Chengdu']
CITY_NAMES_CN = {
    'Beijing': '北京', 'Shanghai': '上海', 'Guangzhou': '广州',
    'Shenzhen': '深圳', 'Chengdu': '成都'
}
CITY_COLORS = {
    'Beijing': '#e41a1c', 'Shanghai': '#377eb8', 'Guangzhou': '#4daf4a',
    'Shenzhen': '#984ea3', 'Chengdu': '#ff7f00'
}

# ---------- 数据加载 ----------
@st.cache_data
def load_data():
    """加载并预处理空气质量数据，仅保留5个核心城市"""
    
    possible_files = ['air_pollution_china.csv', 'air_pollution_china (1).csv', 'air_quality.csv']
    df = None
    
    for fname in possible_files:
        if Path(fname).exists():
            df = pd.read_csv(fname, encoding='utf-8')
            st.success(f"✅ 已加载数据文件：{fname}")
            break
    
    if df is None:
        st.error("❌ 未找到数据文件，请将 CSV 放入项目目录")
        st.info("📁 支持的文件名：air_pollution_china.csv")
        return None
    
    # ---- 标准化列名 ----
    rename_map = {
        'PM2.5 (µg/m³)': 'pm25',
        'PM10 (µg/m³)': 'pm10',
        'NO2 (µg/m³)': 'no2',
        'SO2 (µg/m³)': 'so2',
        'CO (mg/m³)': 'co',
        'O3 (µg/m³)': 'o3',
        'Temperature (°C)': 'temperature',
        'Humidity (%)': 'humidity',
        'Wind Speed (m/s)': 'wind_speed',
        'Wind Direction (°)': 'wind_direction',
        'Pressure (hPa)': 'pressure',
        'Precipitation (mm)': 'precipitation',
        'Visibility (km)': 'visibility',
        'AQI': 'aqi',
        'Season': 'season',
        'City': 'city',
        'Latitude': 'lat',
        'Longitude': 'lon',
        'Day of Week': 'day_of_week',
        'Hour': 'hour',
        'Month': 'month',
        'Year': 'year',
        'Weather Condition': 'weather_condition',
        'Station ID': 'station_id'
    }
    
    for old, new in rename_map.items():
        if old in df.columns:
            df.rename(columns={old: new}, inplace=True)
    
    # ---- 数据类型转换 ----
    numeric_cols = ['pm25', 'pm10', 'no2', 'so2', 'co', 'o3', 
                    'temperature', 'humidity', 'wind_speed', 
                    'pressure', 'precipitation', 'visibility', 'aqi', 'year']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # ---- ★★★ 只保留5个核心城市 ★★★ ----
    if 'city' in df.columns:
        df = df[df['city'].isin(CORE_CITIES)]
    
    # ---- 年份过滤 ----
    if 'year' in df.columns:
        df = df[df['year'] >= 2015]
        df = df[df['year'] <= 2025]
    
    # ---- AQI 等级分类 ----
    if 'aqi' in df.columns:
        def classify_aqi(aqi):
            if pd.isna(aqi):
                return '未知'
            if aqi <= 50:
                return '优'
            elif aqi <= 100:
                return '良'
            elif aqi <= 150:
                return '轻度污染'
            elif aqi <= 200:
                return '中度污染'
            else:
                return '重度污染'
        df['aqi_level'] = df['aqi'].apply(classify_aqi)
    
    # ---- 日期 ----
    if 'year' in df.columns and 'month' in df.columns:
        df['date'] = pd.to_datetime(
            df['year'].astype(str) + '-' + df['month'].astype(str) + '-01',
            errors='coerce'
        )
    
    # ---- 城市中文名 ----
    df['city_cn'] = df['city'].map(CITY_NAMES_CN)
    
    st.info(f"📊 数据概况：{len(df):,} 条记录，{df['city'].nunique()} 个城市，{df['year'].nunique()} 年")
    st.info(f"🏙️ 核心城市：{', '.join([CITY_NAMES_CN[c] for c in df['city'].unique() if c in CITY_NAMES_CN])}")
    return df


df = load_data()
if df is None:
    st.stop()

# ---------- 侧边栏筛选 ----------
st.sidebar.header("🔍 数据筛选")

# 年份
if 'year' in df.columns:
    years = sorted(df['year'].dropna().unique())
    selected_years = st.sidebar.multiselect(
        "📅 选择年份",
        years,
        default=years[-3:] if len(years) >= 3 else years
    )

# 城市（默认全选）
if 'city' in df.columns:
    cities = sorted(df['city'].dropna().unique())
    city_options = [c for c in CORE_CITIES if c in cities]
    selected_cities = st.sidebar.multiselect(
        "🏙️ 选择城市",
        city_options,
        default=city_options
    )

# 季节
if 'season' in df.columns:
    seasons = sorted(df['season'].dropna().unique())
    selected_seasons = st.sidebar.multiselect(
        "🌤️ 选择季节",
        seasons,
        default=seasons
    )

# AQI 区间
if 'aqi' in df.columns:
    min_aqi = int(df['aqi'].min())
    max_aqi = int(df['aqi'].max())
    aqi_range = st.sidebar.slider(
        "🌬️ AQI 区间",
        min_aqi, max_aqi, (min_aqi, max_aqi)
    )

# 应用筛选
filtered_df = df.copy()

if 'year' in df.columns and selected_years:
    filtered_df = filtered_df[filtered_df['year'].isin(selected_years)]

if 'city' in df.columns and selected_cities:
    filtered_df = filtered_df[filtered_df['city'].isin(selected_cities)]

if 'season' in df.columns and selected_seasons:
    filtered_df = filtered_df[filtered_df['season'].isin(selected_seasons)]

if 'aqi' in df.columns:
    filtered_df = filtered_df[
        (filtered_df['aqi'] >= aqi_range[0]) & 
        (filtered_df['aqi'] <= aqi_range[1])
    ]

st.sidebar.markdown(f"**📊 当前筛选：{len(filtered_df):,} 条记录**")

# ---------- 顶部指标 ----------
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    avg_aqi = filtered_df['aqi'].mean() if 'aqi' in filtered_df.columns else 0
    st.metric("🌬️ 平均 AQI", f"{avg_aqi:.1f}")

with col2:
    if 'city' in filtered_df.columns and 'aqi' in filtered_df.columns:
        best_city = filtered_df.groupby('city')['aqi'].mean().idxmin()
        best_city_cn = CITY_NAMES_CN.get(best_city, best_city)
        st.metric("🏆 最优城市", best_city_cn)

with col3:
    if 'city' in filtered_df.columns and 'aqi' in filtered_df.columns:
        worst_city = filtered_df.groupby('city')['aqi'].mean().idxmax()
        worst_city_cn = CITY_NAMES_CN.get(worst_city, worst_city)
        st.metric("⚠️ 最差城市", worst_city_cn)

with col4:
    good_days = len(filtered_df[filtered_df['aqi'] <= 100]) / len(filtered_df) * 100 if len(filtered_df) > 0 else 0
    st.metric("✅ 优良率", f"{good_days:.1f}%")

with col5:
    st.metric("📊 样本数", f"{len(filtered_df):,}")

st.divider()

# ---------- 主导航 ----------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 城市趋势对比", "🏆 城市排名", "🌿 季节与日变化", 
    "📊 污染物构成", "📋 数据浏览"
])

# ===================== Tab 1: 城市趋势对比 =====================
with tab1:
    st.subheader("📈 各城市 AQI 年度变化趋势对比")
    
    if 'year' in filtered_df.columns and 'city' in filtered_df.columns:
        city_trend = filtered_df.groupby(['year', 'city'])['aqi'].mean().reset_index()
        city_trend = city_trend[city_trend['year'] > 2000]
        
        # 添加中文城市名
        city_trend['city_cn'] = city_trend['city'].map(CITY_NAMES_CN)
        
        fig = px.line(
            city_trend, x='year', y='aqi', color='city_cn',
            markers=True,
            title='五大城市 AQI 年度变化趋势对比',
            labels={'year': '年份', 'aqi': '年均 AQI', 'city_cn': '城市'},
            color_discrete_map={v: CITY_COLORS.get(k, None) for k, v in CITY_NAMES_CN.items()}
        )
        fig.update_traces(line=dict(width=3), marker=dict(size=8))
        fig.update_layout(height=450, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)
        
        # 添加解读
        st.caption("💡 **洞察**：北京和成都的 AQI 整体高于上海、广州、深圳，体现了北方采暖排放和盆地地形对空气质量的影响。深圳长期保持最优，反映其产业结构优势。")
    
    # 各城市 AQI 分布箱线图
    st.subheader("📊 各城市 AQI 分布对比")
    
    if 'city' in filtered_df.columns and 'aqi' in filtered_df.columns:
        box_data = filtered_df[['city', 'aqi']].dropna()
        box_data['city_cn'] = box_data['city'].map(CITY_NAMES_CN)
        
        fig2 = px.box(
            box_data, x='city_cn', y='aqi', color='city_cn',
            title='各城市 AQI 分布箱线图',
            labels={'city_cn': '城市', 'aqi': 'AQI'},
            color_discrete_map={v: CITY_COLORS.get(k, None) for k, v in CITY_NAMES_CN.items()}
        )
        fig2.update_layout(height=450, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)
        
        st.caption("💡 **洞察**：箱体越宽表示数据波动越大。北京的 AQI 离散度最大（箱体最宽），说明污染天数和不污染天数交替明显；深圳箱体最窄，空气质量最稳定。")

# ===================== Tab 2: 城市排名 =====================
with tab2:
    st.subheader("🏆 五城空气质量排名")
    
    if 'city' in filtered_df.columns and 'aqi' in filtered_df.columns:
        city_rank = filtered_df.groupby('city')['aqi'].mean().sort_values().reset_index()
        city_rank.columns = ['city', 'aqi']
        city_rank['city_cn'] = city_rank['city'].map(CITY_NAMES_CN)
        city_rank['排名'] = range(1, len(city_rank) + 1)
        
        # 显示排名表格
        st.dataframe(
            city_rank[['排名', 'city_cn', 'aqi']],
            use_container_width=True,
            hide_index=True,
            column_config={
                '排名': st.column_config.NumberColumn('排名'),
                'city_cn': st.column_config.TextColumn('城市'),
                'aqi': st.column_config.NumberColumn('年均 AQI', format='%.1f')
            }
        )
        
        # 排名柱状图
        fig3 = px.bar(
            city_rank, x='aqi', y='city_cn', orientation='h',
            title='五城年均 AQI 排名（越短越好）',
            labels={'aqi': '年均 AQI', 'city_cn': '城市'},
            color='aqi',
            color_continuous_scale='RdYlGn_r',
            text='aqi'
        )
        fig3.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        fig3.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)
    
    # AQI 等级分布
    st.subheader("📊 各城市 AQI 等级构成")
    
    if 'city' in filtered_df.columns and 'aqi_level' in filtered_df.columns:
        level_pivot = filtered_df.pivot_table(
            values='aqi', index='city', columns='aqi_level', aggfunc='count', fill_value=0
        )
        level_pivot.index = [CITY_NAMES_CN.get(c, c) for c in level_pivot.index]
        
        # 按比例堆叠柱状图
        level_pivot_pct = level_pivot.div(level_pivot.sum(axis=1), axis=0) * 100
        
        color_map = {
            '优': '#00e400', '良': '#ffff00', 
            '轻度污染': '#ff7e00', '中度污染': '#ff0000',
            '重度污染': '#99004c', '严重污染': '#7e0023',
            '未知': '#888888'
        }
        available_levels = [l for l in color_map.keys() if l in level_pivot_pct.columns]
        
        fig4 = px.bar(
            level_pivot_pct.reset_index().melt(id_vars='index', var_name='等级', value_name='占比'),
            x='index', y='占比', color='等级',
            title='各城市 AQI 等级占比',
            labels={'index': '城市', '占比': '占比 (%)'},
            color_discrete_map={k: color_map.get(k, '#888') for k in available_levels},
            barmode='stack'
        )
        fig4.update_layout(height=450)
        st.plotly_chart(fig4, use_container_width=True)
        
        st.caption("💡 **洞察**：深圳的「优+良」占比最高，北京的「轻度及以上污染」占比最高。成都的「中度污染」占比较为突出，与盆地地形不利于污染物扩散有关。")

# ===================== Tab 3: 季节与日变化 =====================
with tab3:
    st.subheader("🌿 季节变化规律")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if 'season' in filtered_df.columns and 'city' in filtered_df.columns:
            season_aqi = filtered_df.groupby(['season', 'city'])['aqi'].mean().reset_index()
            season_aqi['city_cn'] = season_aqi['city'].map(CITY_NAMES_CN)
            
            # 按季节排序
            season_order = ['Spring', 'Summer', 'Autumn', 'Winter']
            season_aqi['season'] = pd.Categorical(season_aqi['season'], categories=season_order, ordered=True)
            season_aqi = season_aqi.sort_values('season')
            
            fig5 = px.bar(
                season_aqi, x='season', y='aqi', color='city_cn',
                title='各城市四季平均 AQI 对比',
                labels={'season': '季节', 'aqi': '平均 AQI', 'city_cn': '城市'},
                barmode='group',
                color_discrete_map={v: CITY_COLORS.get(k, None) for k, v in CITY_NAMES_CN.items()}
            )
            fig5.update_layout(height=400)
            st.plotly_chart(fig5, use_container_width=True)
    
    with col2:
        if 'season' in filtered_df.columns and 'city' in filtered_df.columns:
            # 各城市四季箱线图
            season_box = filtered_df[['city', 'season', 'aqi']].dropna()
            season_box['city_cn'] = season_box['city'].map(CITY_NAMES_CN)
            season_box['season'] = pd.Categorical(season_box['season'], categories=season_order, ordered=True)
            
            fig6 = px.box(
                season_box, x='season', y='aqi', color='city_cn',
                title='各城市四季 AQI 分布',
                labels={'season': '季节', 'aqi': 'AQI', 'city_cn': '城市'},
                color_discrete_map={v: CITY_COLORS.get(k, None) for k, v in CITY_NAMES_CN.items()}
            )
            fig6.update_layout(height=400)
            st.plotly_chart(fig6, use_container_width=True)
    
    st.caption("💡 **洞察**：冬季 AQI 显著高于其他季节，尤其是北京和成都。夏季空气质量最佳。这与采暖排放和气象扩散条件的季节性变化高度一致。")
    
    # 日变化规律（小时）
    st.subheader("🕐 日变化规律（逐小时 AQI 变化）")
    
    if 'hour' in filtered_df.columns and 'city' in filtered_df.columns:
        hourly_aqi = filtered_df.groupby(['hour', 'city'])['aqi'].mean().reset_index()
        hourly_aqi['city_cn'] = hourly_aqi['city'].map(CITY_NAMES_CN)
        
        fig7 = px.line(
            hourly_aqi, x='hour', y='aqi', color='city_cn',
            title='各城市逐小时 AQI 变化（日周期）',
            labels={'hour': '小时', 'aqi': '平均 AQI', 'city_cn': '城市'},
            markers=True,
            color_discrete_map={v: CITY_COLORS.get(k, None) for k, v in CITY_NAMES_CN.items()}
        )
        fig7.update_traces(line=dict(width=2.5), marker=dict(size=5))
        fig7.update_layout(height=400, hovermode='x unified')
        st.plotly_chart(fig7, use_container_width=True)
        
        st.caption("💡 **洞察**：早晚通勤高峰时段 AQI 略有升高，可能与机动车排放增加有关。午后（13:00-15:00）AQI 相对较低，与大气扩散条件改善有关。")

# ===================== Tab 4: 污染物构成 =====================
with tab4:
    st.subheader("🔬 各城市污染物构成对比")
    
    pollutant_cols = ['pm25', 'pm10', 'no2', 'so2', 'co', 'o3']
    available = [col for col in pollutant_cols if col in filtered_df.columns]
    
    if available:
        # 各城市污染物平均浓度
        city_pollutants = filtered_df.groupby('city')[available].mean().reset_index()
        city_pollutants['city_cn'] = city_pollutants['city'].map(CITY_NAMES_CN)
        
        # 归一化（便于雷达图对比）
        for col in available:
            max_val = city_pollutants[col].max()
            if max_val > 0:
                city_pollutants[f'{col}_norm'] = city_pollutants[col] / max_val
            else:
                city_pollutants[f'{col}_norm'] = 0
        
        col1, col2 = st.columns(2)
        
        with col1:
            # 雷达图（5个城市）
            fig8 = go.Figure()
            for _, row in city_pollutants.iterrows():
                city_cn = row['city_cn']
                city_eng = row['city']
                color = CITY_COLORS.get(city_eng, '#888')
                fig8.add_trace(go.Scatterpolar(
                    r=[row[f'{col}_norm'] for col in available],
                    theta=[col.upper() for col in available],
                    name=city_cn,
                    line=dict(color=color)
                ))
            fig8.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1],
                        tickvals=[0, 0.5, 1],
                        ticktext=['0%', '50%', '100%']
                    )
                ),
                title='各城市污染物构成雷达图（值越大表示浓度越高）',
                height=500,
                legend=dict(orientation='h', yanchor='bottom', y=-0.15)
            )
            st.plotly_chart(fig8, use_container_width=True)
        
        with col2:
            # 各城市污染物浓度柱状图
            melted = city_pollutants.melt(
                id_vars=['city_cn'], 
                value_vars=available,
                var_name='污染物', 
                value_name='浓度'
            )
            fig9 = px.bar(
                melted, x='city_cn', y='浓度', color='污染物',
                title='各城市主要污染物平均浓度对比',
                labels={'city_cn': '城市', '浓度': '浓度 (µg/m³ 或 mg/m³)'},
                barmode='group'
            )
            fig9.update_layout(height=500)
            st.plotly_chart(fig9, use_container_width=True)
        
        # 相关性热力图（全局）
        st.subheader("📊 污染物相关性分析（全局）")
        corr = filtered_df[available].corr()
        fig10 = px.imshow(
            corr,
            title='污染物相关系数热力图',
            labels={'x': '污染物', 'y': '污染物', 'color': '相关系数'},
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1,
            text_auto='.2f'
        )
        fig10.update_layout(height=450)
        st.plotly_chart(fig10, use_container_width=True)
        
        st.caption("💡 **洞察**：PM2.5 与 PM10 高度相关（r>0.85），说明二者同源性较强。O3 与其他污染物呈负相关或弱相关，其形成机制不同于一次污染物。")

# ===================== Tab 5: 数据浏览 =====================
with tab5:
    st.subheader("📋 数据明细")
    display_df = filtered_df.copy()
    if 'city' in display_df.columns:
        display_df['城市'] = display_df['city'].map(CITY_NAMES_CN)
    st.dataframe(display_df, use_container_width=True, height=500)
    
    # 导出
    csv = filtered_df.to_csv(index=False, encoding='utf-8-sig')
    st.download_button(
        label="📥 导出筛选数据为 CSV",
        data=csv,
        file_name="air_quality_analysis.csv",
        mime="text/csv"
    )

# ---------- 底部 ----------
st.divider()
st.caption("🌿 数据来源：Kaggle - Air Pollution in China (2015-2025) | 可视化工具：Streamlit + Plotly")
st.caption("🏙️ 聚焦城市：北京 · 上海 · 广州 · 深圳 · 成都")