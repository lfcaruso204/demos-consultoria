import base64
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Adobe VIP & Channel Intelligence | LF Consulting",
    page_icon="🅰️",
    layout="wide"
)

def carregar_img_base64(caminho_arquivo):
    caminho = Path(__file__).parent / caminho_arquivo
    if caminho.exists():
        return base64.b64encode(caminho.read_bytes()).decode()
    return None

logo_lf_b64 = carregar_img_base64("lf_logo.png")
logo_adobe_b64 = carregar_img_base64("adobe_logo.png")

# Estilo visual
st.markdown("""
    <style>
    .main {background-color: #fafafa;}
    .stMetric {background-color: #ffffff; padding: 15px; border-radius: 8px; border-left: 4px solid #fa0f00; box-shadow: 0 2px 4px rgba(0,0,0,0.05);}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stAppDeployButton {display: none;}
    .stToolbarActions {visibility: hidden;}
    .header-logos {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: #ffffff;
        padding: 14px 24px;
        border-radius: 10px;
        border-bottom: 3px solid #fa0f00;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        margin-bottom: 18px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# CONTROLE DE ACESSO CENTRALIZADO COM LOGOS
# ---------------------------------------------------------
if "autenticado" not in st.session_state:
    st.session_state["autenticado"] = False

if not st.session_state["autenticado"]:
    col_esq, col_centro, col_dir = st.columns([1, 1.2, 1])
    with col_centro:
        st.markdown("<br>", unsafe_allow_html=True)
        if logo_lf_b64 and logo_adobe_b64:
            st.markdown(f"""
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:20px; padding:10px; background:#fff; border-radius:8px;">
                    <img src="data:image/png;base64,{logo_lf_b64}" style="height:42px;">
                    <span style="color:#cbd5e1; font-size:22px;">|</span>
                    <img src="data:image/png;base64,{logo_adobe_b64}" style="height:34px;">
                </div>
            """, unsafe_allow_html=True)
        st.markdown("### 🔐 Acesso Restrito | Painel Executivo")
        st.caption("Insira o código de acesso exclusivo enviado pela LF Consulting para visualizar a demonstração.")
        
        with st.form("form_login_adobe"):
            senha = st.text_input("Código de acesso:", type="password", placeholder="Digite a chave aqui...")
            submit = st.form_submit_button("Acessar Painel", type="primary", use_container_width=True)
            
            if submit:
                senha_correta = str(st.secrets.get("SENHA_DEMO", "adobe2026")).strip()
                if senha.strip() == senha_correta:
                    st.session_state["autenticado"] = True
                    st.rerun()
                else:
                    st.error("Código incorreto. Verifique a chave enviada.")
    st.stop()


# ---------------------------------------------------------
# CABEÇALHO CORPORATIVO (LF CONSULTING x ADOBE)
# ---------------------------------------------------------
if logo_lf_b64 and logo_adobe_b64:
    st.markdown(f"""
        <div class="header-logos">
            <div style="display:flex; align-items:center; gap:14px;">
                <img src="data:image/png;base64,{logo_lf_b64}" style="height:44px;">
                <span style="color:#64748b; font-size:13px; border-left:1px solid #cbd5e1; padding-left:12px;">
                    Data Science, BI & Process Facilitation
                </span>
            </div>
            <div>
                <img src="data:image/png;base64,{logo_adobe_b64}" style="height:36px;">
            </div>
        </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# 1. BASE SINTÉTICA ADOBE VIP + PARCEIROS + RISCO VIP -> ETLA
# ---------------------------------------------------------

@st.cache_data
def gerar_dados_adobe_vip(n_registros=600):
    np.random.seed(99)
    
    prefixos = [
        "Grupo", "Companhia", "Empresas", "Corporação", "Holding",
        "Indústrias", "Banco", "Rede", "Laboratórios", "Varejo",
        "Telecom", "Seguradora", "Mídia", "Agência", "Construtora"
    ]
    nucleos = [
        "Júpiter", "Saturno", "Órion", "Andrômeda", "Vega", "Altair",
        "Sirius", "Antares", "Centauro", "Fênix", "Atlas", "Titã",
        "Netuno", "Mercúrio", "Apolo", "Polaris", "Horizonte", "Vértice",
        "Ômega", "Delta", "Nexus", "Helios", "Cassiopeia", "Pégaso"
    ]
    sufixos = ["S/A", "Brasil", "Global", "Participações", "Corp", "Holdings"]
    
    nomes_contas = [
        f"{prefixos[i % len(prefixos)]} {nucleos[(i * 7) % len(nucleos)]} {sufixos[(i * 3) % len(sufixos)]} ({700+i})"
        for i in range(n_registros)
    ]

    parceiros = [
        'PARS (VAD)',
        'Brasoftware',
        'SoftwareONE',
        'TD SYNNEX',
        'Ingram Micro',
        'Insight Brasil'
    ]
    clouds = [
        'Creative Cloud for Enterprise (VIP)',
        'Acrobat Pro / Sign (Document Cloud)',
        'Substance 3D & Frame.io',
        'Creative Cloud Teams (VIP Select)'
    ]
    segmentos = ['COM', 'EDUC', 'GOV']
    
    df = pd.DataFrame({
        'Conta_Cliente': nomes_contas,
        'Parceiro_Canal': np.random.choice(parceiros, n_registros, p=[0.24, 0.22, 0.18, 0.14, 0.12, 0.10]),
        'Cloud_Principal': np.random.choice(clouds, n_registros, p=[0.48, 0.30, 0.10, 0.12]),
        'Segmento': np.random.choice(segmentos, n_registros, p=[0.55, 0.25, 0.20]),
        'ARR_VIP_USD': np.round(np.random.lognormal(mean=10.1, sigma=0.82, size=n_registros), 2),
        'Seats_VIP': np.random.randint(15, 650, n_registros),
        'Crescimento_Seats_12m_Pct': np.round(np.random.uniform(-10, 85, n_registros), 1),
        'Holding_Possui_ETLA': np.random.binomial(1, 0.25, n_registros),
        'Qtd_VIP_IDs_Grupo': np.random.randint(1, 6, n_registros),
        'Taxa_Ativacao_Console_Pct': np.round(np.random.uniform(35, 100, n_registros), 1),
        'Uso_Firefly_GenAI_Pct': np.round(np.random.uniform(5, 95, n_registros), 1),
        'Renovacoes_VIP_Anteriores': np.random.randint(0, 6, n_registros),
        'Dias_Para_Aniversario_VIP': np.random.randint(5, 210, n_registros),
        # Métricas Operacionais do Parceiro / Deal Desk
        'SLA_Cotacao_Parceiro_Dias': np.round(np.random.gamma(shape=2.0, scale=2.5, size=n_registros), 1),
        'Atrito_Admin_Console': np.random.binomial(1, 0.20, n_registros)
    })
    
    # Target 1: Probabilidade histórica de renovação no modelo VIP
    score_ren = (
        0.45 * (df['Taxa_Ativacao_Console_Pct'] / 100) +
        0.22 * (df['Uso_Firefly_GenAI_Pct'] / 100) +
        0.18 * np.minimum(df['Renovacoes_VIP_Anteriores'] / 4.0, 1.0) -
        0.18 * df['Atrito_Admin_Console'] +
        np.random.normal(0, 0.06, n_registros)
    )
    df['Renovou_VIP_Historico'] = (score_ren > 0.36).astype(int)
    
    # Target 2: Risco de Evasão VIP -> ETLA (contratos grandes, holding com ETLA, múltiplos VIP IDs)
    score_etla = (
        0.35 * np.minimum(df['ARR_VIP_USD'] / 120000.0, 1.0) +
        0.30 * df['Holding_Possui_ETLA'] +
        0.20 * np.minimum((df['Qtd_VIP_IDs_Grupo'] - 1) / 4.0, 1.0) +
        0.15 * np.maximum(df['Crescimento_Seats_12m_Pct'] / 85.0, 0) +
        np.random.normal(0, 0.05, n_registros)
    )
    df['Risco_Migracao_ETLA_Pct'] = np.round(np.clip(score_etla * 100, 5, 98), 1)
    
    return df

df = gerar_dados_adobe_vip()

# ---------------------------------------------------------
# 2. MODELO PREDITIVO DE RENOVAÇÃO VIP
# ---------------------------------------------------------
@st.cache_resource
def treinar_modelo_vip(data):
    features = [
        'ARR_VIP_USD', 'Seats_VIP', 'Taxa_Ativacao_Console_Pct',
        'Uso_Firefly_GenAI_Pct', 'Renovacoes_VIP_Anteriores',
        'SLA_Cotacao_Parceiro_Dias', 'Atrito_Admin_Console'
    ]
    X = data[features]
    y = data['Renovou_VIP_Historico']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    clf = RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    
    data['Prob_Renovacao_VIP_Pct'] = np.round(clf.predict_proba(X)[:, 1] * 100, 1)
    imp = pd.DataFrame({'Driver': features, 'Importância': clf.feature_importances_}).sort_values('Importância', ascending=True)
    return data, imp

df, importancias = treinar_modelo_vip(df)

def definir_nba_vip(row):
    if row['Risco_Migracao_ETLA_Pct'] >= 70:
        return (
            "🛡️ Blindagem VIP: Risco de Migração ETLA",
            "Consolidar VIP IDs em VIP Select 3-Year Commit com parceiro antes da abordagem Enterprise/ETLA."
        )
    elif row['Prob_Renovacao_VIP_Pct'] < 55:
        return (
            "🚨 Salvamento VIP: Baixa Adoção",
            "Acionar parceiro + CSM Adobe para destravar licenças ociosas no Admin Console."
        )
    elif row['Uso_Firefly_GenAI_Pct'] < 35 and row['Prob_Renovacao_VIP_Pct'] >= 65:
        return (
            "✨ Upsell Firefly / Acrobat AI",
            "Promover workshop conjunto com o parceiro para expandir créditos generativos na renovação VIP."
        )
    return (
        "✅ Renovação VIP Saudável",
        "Manter cadência de aniversário VIP com o parceiro e validar expansão de seats."
    )

nba_df = pd.DataFrame(df.apply(definir_nba_vip, axis=1).tolist(), index=df.index)
df['Categoria_NBA'] = nba_df.iloc[:, 0]
df['Next_Best_Action'] = nba_df.iloc[:, 1]


# ---------------------------------------------------------
# 3. SIDEBAR COM FILTROS DROPDOWN (VISÃO LIMPA)
# ---------------------------------------------------------
st.sidebar.title("🅰️ Adobe VIP & Channel Ops")
st.sidebar.caption("Gestão de Carteira VIP, Parceiros & Blindagem ETLA")

parc_opcoes = ["Todos"] + sorted(df['Parceiro_Canal'].unique().tolist())
parceiro_sel = st.sidebar.selectbox("Parceiro / Canal:", options=parc_opcoes, index=0)

seg_opcoes = ["Todos"] + sorted(df['Segmento'].unique().tolist())
seg_sel = st.sidebar.selectbox("Segmento (COM / EDUC / GOV):", options=seg_opcoes, index=0)

cloud_opcoes = ["Todos"] + sorted(df['Cloud_Principal'].unique().tolist())
cloud_sel = st.sidebar.selectbox("Solução / Cloud VIP:", options=cloud_opcoes, index=0)

nba_opcoes = ["Todos"] + sorted(df['Categoria_NBA'].unique().tolist())
nba_sel = st.sidebar.selectbox("Filtro Next Best Action:", options=nba_opcoes, index=0)

df_filt = df.copy()
if parceiro_sel != "Todos":
    df_filt = df_filt[df_filt['Parceiro_Canal'] == parceiro_sel]
if seg_sel != "Todos":
    df_filt = df_filt[df_filt['Segmento'] == seg_sel]
if cloud_sel != "Todos":
    df_filt = df_filt[df_filt['Cloud_Principal'] == cloud_sel]
if nba_sel != "Todos":
    df_filt = df_filt[df_filt['Categoria_NBA'] == nba_sel]

# ---------------------------------------------------------
# 4. KPIS DE CARTEIRA VIP E CANAIS
# ---------------------------------------------------------
st.title("🅰️ Inteligência de Carteira VIP, Performance de Parceiros & Radar ETLA")
st.markdown("**Proposta de Valor:** Maximizar a taxa de renovação VIP via parceiros, blindar contratos estratégicos contra migração não planejada para ETLA e identificar os canais de maior conversão.")

c1, c2, c3, c4 = st.columns(4)
arr_vip_total = df_filt['ARR_VIP_USD'].sum()
prob_media_vip = df_filt['Prob_Renovacao_VIP_Pct'].mean() if len(df_filt) > 0 else 0
arr_risco_etla = df_filt[df_filt['Risco_Migracao_ETLA_Pct'] >= 70]['ARR_VIP_USD'].sum()
arr_risco_churn = df_filt[df_filt['Prob_Renovacao_VIP_Pct'] < 55]['ARR_VIP_USD'].sum()

c1.metric("ARR Carteira VIP (USD)", f"US$ {arr_vip_total/1e6:.2f} M")
c2.metric("Prob. Média Renovação VIP", f"{prob_media_vip:.1f}%", delta="Benchmark Canal: 90%")
c3.metric("ARR VIP com Risco → ETLA", f"US$ {arr_risco_etla/1e6:.2f} M", delta="Alerta de migração de carteira", delta_color="inverse")
c4.metric("ARR VIP em Risco de Churn", f"US$ {arr_risco_churn/1e6:.2f} M", delta="Baixa ativação no console", delta_color="inverse")

st.divider()

# ---------------------------------------------------------
# 5. ABAS EXECUTIVAS (VIP, PARCEIROS, SIMULADOR E GRAFO)
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🏆 1. Top Contratos VIP & Risco ETLA",
    "🤝 2. Scorecard de Parceiros & Radar GOV",
    "💰 3. Simulador de Taxa de Renovação (Receita Target)",
    "🧩 4. Clusterização de Parceiros & Drivers de Renovação"
])

# --- ABA 1: TOP CONTRATOS VIP + RADAR VIP -> ETLA ---
with tab1:
    st.subheader("🏆 Top Contratos VIP: Probabilidade de Renovação & Risco de Migração para ETLA")
    st.markdown("Ranking dos maiores contratos **VIP / VIP Marketplace** cruzando a **probabilidade histórica de renovação** com o **risco de migração para ETLA** (baseado em tamanho do contrato, múltiplos VIP IDs e vínculo com holding ETLA).")

    top_n = st.slider("Quantidade de Top Contratos VIP:", min_value=5, max_value=30, value=12)
    top_vip = df_filt.sort_values('ARR_VIP_USD', ascending=False).head(top_n).copy()

    col_t1, col_t2 = st.columns([1.45, 1])
    with col_t1:
        st.dataframe(
            top_vip[[
                'Conta_Cliente', 'Parceiro_Canal', 'ARR_VIP_USD',
                'Dias_Para_Aniversario_VIP', 'Qtd_VIP_IDs_Grupo',
                'Prob_Renovacao_VIP_Pct', 'Risco_Migracao_ETLA_Pct', 'Next_Best_Action'
            ]],
            column_config={
                "ARR_VIP_USD": st.column_config.NumberColumn("ARR VIP (US$)", format="$ %.2f"),
                "Prob_Renovacao_VIP_Pct": st.column_config.ProgressColumn(
                    "Prob. Renovação VIP",
                    help="Probabilidade histórica de renovar no VIP",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                ),
                "Risco_Migracao_ETLA_Pct": st.column_config.ProgressColumn(
                    "Risco Ir p/ ETLA",
                    help="Risco de sair do VIP e virar contrato ETLA",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                ),
            },
            use_container_width=True,
            hide_index=True
        )

    with col_t2:
        fig_etla = px.scatter(
            df_filt,
            x='Prob_Renovacao_VIP_Pct',
            y='Risco_Migracao_ETLA_Pct',
            size='ARR_VIP_USD',
            color='Parceiro_Canal',
            hover_data=['Conta_Cliente', 'Seats_VIP', 'Qtd_VIP_IDs_Grupo'],
            title="Matriz de Decisão VIP: Renovação vs. Risco de Virar ETLA",
            labels={
                'Prob_Renovacao_VIP_Pct': 'Probabilidade de Renovação VIP (%)',
                'Risco_Migracao_ETLA_Pct': 'Risco de Migração VIP → ETLA (%)'
            }
        )
        fig_etla.add_hline(y=70, line_dash="dash", line_color="#f59e0b", annotation_text="Alerta Migração ETLA (>70%)")
        fig_etla.add_vline(x=55, line_dash="dash", line_color="#dc2626", annotation_text="Risco Churn (<55%)")
        st.plotly_chart(fig_etla, use_container_width=True)

    st.info("🛡️ **Estratégia de Blindagem VIP:** Contas no quadrante superior direito (alta renovação + alto risco de virar ETLA) são clientes satisfeitos que cresceram rápido ou têm holding com ETLA. O movimento ideal é propor **VIP Select 3-Year Commit** via parceiro antes da abertura de janela ETLA.")

# --- ABA 2: SCORECARD DE PERFORMANCE DOS PARCEIROS ---
with tab2:
    st.subheader("🤝 Scorecard Executivo de Performance dos Parceiros (Canais VIP)")
    
    parc_stats = df_filt.groupby('Parceiro_Canal').agg(
        Total_Contas=('Conta_Cliente', 'count'),
        ARR_Total_USD=('ARR_VIP_USD', 'sum'),
        Taxa_Renovacao_Historica_Pct=('Renovou_VIP_Historico', lambda x: np.round(x.mean() * 100, 1)),
        Prob_Renovacao_Futura_Pct=('Prob_Renovacao_VIP_Pct', lambda x: np.round(x.mean(), 1)),
        SLA_Medio_Cotacao_Dias=('SLA_Cotacao_Parceiro_Dias', lambda x: np.round(x.mean(), 1)),
        ARR_Risco_ETLA_USD=('ARR_VIP_USD', lambda x: x[df_filt.loc[x.index, 'Risco_Migracao_ETLA_Pct'] >= 70].sum())
    ).reset_index().sort_values('ARR_Total_USD', ascending=False)

    st.dataframe(
        parc_stats,
        column_config={
            "ARR_Total_USD": st.column_config.NumberColumn("ARR VIP Gerido (US$)", format="$ %.2f"),
            "ARR_Risco_ETLA_USD": st.column_config.NumberColumn("ARR sob Risco ETLA (US$)", format="$ %.2f"),
            "Taxa_Renovacao_Historica_Pct": st.column_config.ProgressColumn(
                "Taxa Renovação Histórica", format="%.1f%%", min_value=0, max_value=100
            ),
        },
        use_container_width=True,
        hide_index=True
    )

    p1, p2 = st.columns(2)
    with p1:
        fig_p_arr = px.bar(
            parc_stats,
            x='Parceiro_Canal',
            y='ARR_Total_USD',
            color='Taxa_Renovacao_Historica_Pct',
            color_continuous_scale=['#dc2626', '#f59e0b', '#16a34a'],
            title="Volume de ARR VIP por Parceiro (Cor = Taxa Histórica de Renovação %)",
            labels={'ARR_Total_USD': 'ARR VIP (US$)', 'Parceiro_Canal': 'Parceiro'}
        )
        st.plotly_chart(fig_p_arr, use_container_width=True)

    with p2:
        fig_p_sla = px.bar(
            parc_stats.sort_values('SLA_Medio_Cotacao_Dias', ascending=False),
            x='Parceiro_Canal',
            y='SLA_Medio_Cotacao_Dias',
            color='Prob_Renovacao_Futura_Pct',
            title="Agilidade Operacional: SLA Médio de Cotação/Renovação por Parceiro (Dias)",
            labels={'SLA_Medio_Cotacao_Dias': 'Dias Médios para Fechar Renovação', 'Parceiro_Canal': 'Parceiro'}
        )
        st.plotly_chart(fig_p_sla, use_container_width=True)

    st.divider()
    st.subheader("🏛️ Radar Preditivo Setor Público (GOV): Pregões, Orçamento & Janela de Empenho")
    st.markdown("Como contratos **GOV** seguem regras de licitação/pregão e calendário orçamentário (muitas vezes descolados da data padrão de aniversário VIP), este painel aplica **Análise Preditiva de Janela Licitatória** para antecipar a ação do parceiro.")

    df_gov = df_filt[df_filt['Segmento'] == 'GOV'].copy()

    if len(df_gov) > 0:
        np.random.seed(42)
        # Variáveis específicas de comportamento GOV baseadas no histórico e tamanho do contrato
        df_gov['Risco_Prego_Concorrencia_Pct'] = np.round(
            np.clip((df_gov['ARR_VIP_USD'] / 1500.0) + (100 - df_gov['Taxa_Ativacao_Console_Pct']) * 0.45 + np.random.uniform(5, 25, len(df_gov)), 10, 96),
            1
        )
        df_gov['Status_Orcamento_GOV'] = np.where(
            df_gov['Dias_Para_Aniversario_VIP'] <= 45, "🔴 Crítico: Risco de Perda de Prazo Licitatório",
            np.where(df_gov['Dias_Para_Aniversario_VIP'] <= 110, "🟡 Janela Ideal: Iniciar Termo de Referência / Ata", "🟢 Planejamento: Mapear Dotação Orçamentária")
        )
        df_gov['Modalidade_Prevista'] = np.where(
            df_gov['ARR_VIP_USD'] >= 45000, "Pregão Eletrônico / Edital Próprio",
            np.where(df_gov['Qtd_VIP_IDs_Grupo'] >= 3, "Adesão a Ata (Carona)", "Dispensa / Renovação Direta VIP GOV")
        )

        g1, g2, g3 = st.columns(3)
        arr_gov = df_gov['ARR_VIP_USD'].sum()
        arr_gov_alerta = df_gov[df_gov['Dias_Para_Aniversario_VIP'] <= 90]['ARR_VIP_USD'].sum()
        prob_gov = df_gov['Prob_Renovacao_VIP_Pct'].mean()

        g1.metric("ARR Total Carteira GOV", f"US$ {arr_gov/1e6:.2f} M", delta=f"{len(df_gov)} órgãos públicos")
        g2.metric("ARR GOV em Janela Crítica (<90d)", f"US$ {arr_gov_alerta/1e6:.2f} M", delta="Exige Termo de Ref. imediato", delta_color="inverse")
        g3.metric("Previsibilidade Média GOV", f"{prob_gov:.1f}%", delta="Alta volatilidade licitatória", delta_color="off")

        col_gov1, col_gov2 = st.columns([1.15, 1])
        with col_gov1:
            fig_gov_timeline = px.scatter(
                df_gov,
                x='Dias_Para_Aniversario_VIP',
                y='Risco_Prego_Concorrencia_Pct',
                size='ARR_VIP_USD',
                color='Status_Orcamento_GOV',
                hover_data=['Conta_Cliente', 'Parceiro_Canal', 'Modalidade_Prevista'],
                color_discrete_map={
                    "🔴 Crítico: Risco de Perda de Prazo Licitatório": "#dc2626",
                    "🟡 Janela Ideal: Iniciar Termo de Referência / Ata": "#f59e0b",
                    "🟢 Planejamento: Mapear Dotação Orçamentária": "#16a34a"
                },
                title="Linha do Tempo Licitatória GOV: Dias até Vencimento vs. Risco de Pregão",
                labels={
                    'Dias_Para_Aniversario_VIP': 'Dias até Vencimento / Fim de Vigência',
                    'Risco_Prego_Concorrencia_Pct': 'Probabilidade de Abertura de Pregão (%)'
                }
            )
            fig_gov_timeline.add_vline(x=90, line_dash="dash", line_color="#f59e0b", annotation_text="Prazo Mínimo Edital (90d)")
            st.plotly_chart(fig_gov_timeline, use_container_width=True)

        with col_gov2:
            gov_parceiro = df_gov.groupby('Parceiro_Canal').agg(
                ARR_GOV=('ARR_VIP_USD', 'sum'),
                Taxa_Sucesso_GOV=('Prob_Renovacao_VIP_Pct', 'mean')
            ).reset_index().sort_values('ARR_GOV', ascending=False)

            fig_gov_parc = px.bar(
                gov_parceiro,
                x='Parceiro_Canal',
                y='ARR_GOV',
                color='Taxa_Sucesso_GOV',
                color_continuous_scale=['#dc2626', '#f59e0b', '#16a34a'],
                title="Especialização GOV por Parceiro (ARR & Taxa de Retenção GOV)",
                labels={'ARR_GOV': 'ARR GOV (US$)', 'Parceiro_Canal': 'Parceiro', 'Taxa_Sucesso_GOV': 'Retenção GOV (%)'}
            )
            st.plotly_chart(fig_gov_parc, use_container_width=True)

        st.markdown("#### 📋 Fila de Antecipação GOV (Órgãos que exigem ação antes do vencimento)")
        st.dataframe(
            df_gov.sort_values('Dias_Para_Aniversario_VIP', ascending=True)[[
                'Conta_Cliente', 'Parceiro_Canal', 'ARR_VIP_USD',
                'Dias_Para_Aniversario_VIP', 'Modalidade_Prevista',
                'Risco_Prego_Concorrencia_Pct', 'Status_Orcamento_GOV'
            ]].head(10),
            column_config={
                "ARR_VIP_USD": st.column_config.NumberColumn("ARR GOV (US$)", format="$ %.2f"),
                "Risco_Prego_Concorrencia_Pct": st.column_config.ProgressColumn(
                    "Risco Pregão/Edital", format="%.1f%%", min_value=0, max_value=100
                ),
            },
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Nenhum contrato GOV selecionado nos filtros atuais.")


# --- ABA 3: SIMULADOR DE TAXA DE RENOVAÇÃO (%) ---
with tab3:
    st.subheader("💰 Simulador de Receita por Taxa de Renovação VIP (%)")
    st.markdown("Simule o impacto financeiro direto na carteira ao elevar a **Taxa Geral de Renovação** através de ações preventivas com parceiros e clientes.")

    taxa_atual_hist = (df_filt['Renovou_VIP_Historico'].mean() * 100) if len(df_filt) > 0 else 75.0
    receita_atual_projetada = arr_vip_total * (taxa_atual_hist / 100)

    col_sim1, col_sim2 = st.columns([1.2, 1])
    with col_sim1:
        taxa_alvo_pct = st.slider(
            "Simular Taxa de Renovação Alvo da Carteira (%):",
            min_value=50.0,
            max_value=98.0,
            value=min(round(taxa_atual_hist + 8.0, 1), 95.0),
            step=0.5,
            format="%.1f%%"
        )
        upsell_medio_pct = st.slider(
            "Expansão Média de Seats / Preço nas Renovações (%):",
            min_value=0.0,
            max_value=25.0,
            value=5.0,
            step=1.0,
            format="%.1f%%"
        )

    receita_simulada_base = arr_vip_total * (taxa_alvo_pct / 100)
    receita_com_expansao = receita_simulada_base * (1 + upsell_medio_pct / 100)
    ganho_incremental = receita_com_expansao - receita_atual_projetada
    receita_perdida_churn = max(arr_vip_total - receita_simulada_base, 0)

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Taxa Atual (Baseline)", f"{taxa_atual_hist:.1f}%", delta=f"US$ {receita_atual_projetada/1e6:.2f} M")
    m2.metric("Receita Renovada Simulada", f"US$ {receita_com_expansao/1e6:.2f} M", delta=f"Alvo: {taxa_alvo_pct:.1f}% + {upsell_medio_pct:.0f}% exp.")
    m3.metric("Ganho Incremental vs. Atual", f"+ US$ {ganho_incremental:,.2f}", delta="Receita Extra Gerada")
    m4.metric("Gap / Perda Não Renovada", f"US$ {receita_perdida_churn:,.2f}", delta="Oportunidade residual", delta_color="inverse")

    c_sim_left, c_sim_right = st.columns([1.15, 1])
    with c_sim_left:
        df_comp_ren = pd.DataFrame({
            'Cenário': ['1. Cenário Atual (Baseline)', '2. Cenário Simulado (Sem Expansão)', '3. Cenário Simulado (+ Expansão Seats)'],
            'Receita_USD': [receita_atual_projetada, receita_simulada_base, receita_com_expansao]
        })
        fig_bar_ren = px.bar(
            df_comp_ren,
            x='Cenário',
            y='Receita_USD',
            text_auto='.3s',
            color='Cenário',
            color_discrete_sequence=['#94a3b8', '#0284c7', '#16a34a'],
            title="Comparativo de Receita Renovada: Baseline vs. Meta Simulada (US$)",
            labels={'Receita_USD': 'Receita Anual (US$)', 'Cenário': ''}
        )
        fig_bar_ren.update_layout(showlegend=False)
        st.plotly_chart(fig_bar_ren, use_container_width=True)

    with c_sim_right:
        df_donut = pd.DataFrame({
            'Status': ['Receita Renovada (Base)', 'Receita Incremental (Expansão)', 'Não Renovado (Churn)'],
            'Valor': [receita_simulada_base, max(receita_com_expansao - receita_simulada_base, 0), receita_perdida_churn]
        })
        fig_donut = px.pie(
            df_donut,
            values='Valor',
            names='Status',
            hole=0.55,
            title=f"Distribuição da Carteira com {taxa_alvo_pct:.1f}% de Renovação",
            color='Status',
            color_discrete_map={
                'Receita Renovada (Base)': '#0284c7',
                'Receita Incremental (Expansão)': '#16a34a',
                'Não Renovado (Churn)': '#ef4444'
            }
        )
        fig_donut.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_donut, use_container_width=True)


# --- ABA 4: CLUSTERIZAÇÃO DE PARCEIROS & DRIVERS DE RENOVAÇÃO ---
with tab4:
    st.subheader("🧩 Clusterização de Parceiros (Machine Learning) & Fatores Críticos de Renovação")
    st.markdown("Segmentação não supervisionada (**K-Means Clustering**) agrupando os parceiros pelo perfil de carteira, porte médio de contratos, mix de segmentos (COM/EDUC/GOV) e eficiência de renovação, identificando o que mais interfere no resultado de cada cluster.")

    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    # Agrega métricas detalhadas por parceiro usando a base completa para estabilidade do modelo
    df_parc_cluster = df.groupby('Parceiro_Canal').agg(
        Qtd_Contratos=('Conta_Cliente', 'count'),
        ARR_Total_USD=('ARR_VIP_USD', 'sum'),
        Ticket_Medio_USD=('ARR_VIP_USD', 'mean'),
        Taxa_Renovacao_Pct=('Renovou_VIP_Historico', lambda x: np.round(x.mean() * 100, 1)),
        Media_Ativacao_Console=('Taxa_Ativacao_Console_Pct', lambda x: np.round(x.mean(), 1)),
        Media_Uso_Firefly=('Uso_Firefly_GenAI_Pct', lambda x: np.round(x.mean(), 1)),
        SLA_Medio_Dias=('SLA_Cotacao_Parceiro_Dias', lambda x: np.round(x.mean(), 1)),
        Pct_Contratos_GOV=('Segmento', lambda x: np.round((x == 'GOV').mean() * 100, 1)),
        Risco_Medio_ETLA=('Risco_Migracao_ETLA_Pct', lambda x: np.round(x.mean(), 1))
    ).reset_index()

    # Aplica K-Means com 3 Clusters de Perfil de Canal
    features_cluster = ['ARR_Total_USD', 'Taxa_Renovacao_Pct', 'Media_Ativacao_Console', 'SLA_Medio_Dias', 'Pct_Contratos_GOV']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_parc_cluster[features_cluster])

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_parc_cluster['Cluster_ID'] = kmeans.fit_predict(X_scaled)

    # Nomeia os clusters dinamicamente com base na performance de renovação e volume
    ordem_clusters = df_parc_cluster.groupby('Cluster_ID')['Taxa_Renovacao_Pct'].mean().sort_values(ascending=False).index.tolist()
    mapa_nomes_cluster = {
        ordem_clusters[0]: "🏆 Cluster 1: Parceiros High-Performance & Retenção",
        ordem_clusters[1]: "🚀 Cluster 2: Parceiros Volume & Expansão (Foco Adoção)",
        ordem_clusters[2]: "⚠️ Cluster 3: Parceiros Complexos / Foco GOV & SLA"
    }
    df_parc_cluster['Perfil_Cluster'] = df_parc_cluster['Cluster_ID'].map(mapa_nomes_cluster)

    cl1, cl2 = st.columns([1.25, 1])
    with cl1:
        fig_cluster = px.scatter(
            df_parc_cluster,
            x='Media_Ativacao_Console',
            y='Taxa_Renovacao_Pct',
            size='ARR_Total_USD',
            color='Perfil_Cluster',
            text='Parceiro_Canal',
            hover_data=['Qtd_Contratos', 'Ticket_Medio_USD', 'SLA_Medio_Dias', 'Pct_Contratos_GOV'],
            color_discrete_map={
                "🏆 Cluster 1: Parceiros High-Performance & Retenção": "#16a34a",
                "🚀 Cluster 2: Parceiros Volume & Expansão (Foco Adoção)": "#0284c7",
                "⚠️ Cluster 3: Parceiros Complexos / Foco GOV & SLA": "#f59e0b"
            },
            title="Mapa de Clusters: Ativação Técnica vs. Taxa de Renovação (Tamanho = ARR)",
            labels={
                'Media_Ativacao_Console': 'Ativação Média no Admin Console (%)',
                'Taxa_Renovacao_Pct': 'Taxa Histórica de Renovação (%)',
                'Perfil_Cluster': 'Cluster'
            }
        )
        fig_cluster.update_traces(textposition='top center')
        fig_cluster.update_layout(
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="left", x=0),
            margin=dict(l=10, r=15, t=45, b=90),
            height=450
        )
        st.plotly_chart(fig_cluster, use_container_width=True)

    with cl2:
        st.markdown("#### 📋 Classificação dos Parceiros por Cluster")
        st.dataframe(
            df_parc_cluster[[
                'Parceiro_Canal', 'Perfil_Cluster', 'Qtd_Contratos',
                'Ticket_Medio_USD', 'Taxa_Renovacao_Pct', 'Pct_Contratos_GOV'
            ]].sort_values('Taxa_Renovacao_Pct', ascending=False),
            column_config={
                "Ticket_Medio_USD": st.column_config.NumberColumn("Ticket Médio", format="$ %.0f"),
                "Taxa_Renovacao_Pct": st.column_config.NumberColumn("Renovação", format="%.1f%%"),
                "Pct_Contratos_GOV": st.column_config.NumberColumn("% GOV", format="%.1f%%"),
            },
            use_container_width=True,
            hide_index=True
        )

    st.divider()
    st.subheader("🔍 Principais Fatores que Interferem na Renovação em Cada Cluster")
    
    cluster_escolhido = st.selectbox(
        "Selecione o Cluster para diagnosticar os drivers de renovação e plano de ação:",
        options=sorted(df_parc_cluster['Perfil_Cluster'].unique().tolist())
    )

    parceiros_do_cluster = df_parc_cluster[df_parc_cluster['Perfil_Cluster'] == cluster_escolhido]['Parceiro_Canal'].tolist()
    df_sub_cluster = df[df['Parceiro_Canal'].isin(parceiros_do_cluster)]

    # Treina um modelo específico para extrair o que mais pesa na renovação DENTRO daquele cluster
    feats_sub = [
        'ARR_VIP_USD', 'Taxa_Ativacao_Console_Pct', 'Uso_Firefly_GenAI_Pct',
        'Renovacoes_VIP_Anteriores', 'SLA_Cotacao_Parceiro_Dias', 'Atrito_Admin_Console'
    ]
    clf_sub = RandomForestClassifier(n_estimators=80, max_depth=4, random_state=42)
    clf_sub.fit(df_sub_cluster[feats_sub], df_sub_cluster['Renovou_VIP_Historico'])

    imp_sub = pd.DataFrame({
        'Fator_Critico': [
            'Valor do Contrato (ARR)',
            'Ativação no Admin Console',
            'Uso de Firefly GenAI',
            'Histórico de Renovações Anteriores',
            'SLA de Cotação do Parceiro (Dias)',
            'Atrito Técnico (SSO / Admin Console)'
        ],
        'Impacto_Pct': np.round(clf_sub.feature_importances_ * 100, 1)
    }).sort_values('Impacto_Pct', ascending=True)

    d1, d2 = st.columns([1.15, 1])
    with d1:
        titulo_cluster = cluster_escolhido.split(':')[0]
        fig_drivers_cl = px.bar(
            imp_sub,
            x='Impacto_Pct',
            y='Fator_Critico',
            text='Impacto_Pct',
            orientation='h',
            color_discrete_sequence=['#fa0f00'],
            title=f"O que mais define a Renovação no {titulo_cluster} (%)",
            labels={'Impacto_Pct': 'Peso na Decisão de Renovação (%)', 'Fator_Critico': ''}
        )
        fig_drivers_cl.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_drivers_cl.update_xaxes(range=(0, max(imp_sub['Impacto_Pct']) + 12))
        st.plotly_chart(fig_drivers_cl, use_container_width=True)

    with d2:
        st.markdown(f"**Parceiros neste grupo:** `{', '.join(parceiros_do_cluster)}`")
        if "Cluster 1" in cluster_escolhido:
            st.success("""
            **Diagnóstico & Estratégia de Gestão:**
            * **Perfil:** Alta maturidade técnica, excelente taxa de ativação no Admin Console e renovações previsíveis.
            * **Principal Fator:** Expansão de **Firefly GenAI** e histórico de relacionamento.
            * **Ação para Larissa:** Focar em **VIP Select 3-Year Commit** e campanhas conjuntas de Upsell Multi-Cloud, pois a base já está bem cuidada.
            """)
        elif "Cluster 2" in cluster_escolhido:
            st.info("""
            **Diagnóstico & Estratégia de Gestão:**
            * **Perfil:** Alto volume de contratos comerciais (`COM`) e ticket médio competitivo, mas com margem para melhorar o onboarding técnico.
            * **Principal Fator:** **Taxa de Ativação no Admin Console** nos primeiros 60 dias.
            * **Ação para Larissa:** Disponibilizar CSM/Especialista Adobe para workshops de ativação nos maiores contratos desse grupo 90 dias antes do aniversário.
            """)
        else:
            st.warning("""
            **Diagnóstico & Estratégia de Gestão:**
            * **Perfil:** Alta concentração de contas **GOV / EDUC** ou maior **SLA de Cotação**, gerando volatilidade nas datas de renovação.
            * **Principal Fator:** **SLA de Cotação do Parceiro** e antecipação de janelas licitatórias/orçamentárias.
            * **Ação para Larissa:** Instituir ritual quinzenal de acompanhamento de editais/atas 120 dias antes do vencimento e cobrar agilidade na mesa de cotação.
            """)
