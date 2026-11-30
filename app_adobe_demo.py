import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Adobe VIP & Channel Intelligence | Demo Executiva",
    page_icon="🅰️",
    layout="wide"
)

# Esconde apenas o menu superior direito e o rodapé do Streamlit (mantendo a seta da sidebar visível)
st.markdown("""
    <style>
    .main {background-color: #fafafa;}
    .stMetric {background-color: #ffffff; padding: 15px; border-radius: 8px; border-left: 4px solid #fa0f00; box-shadow: 0 2px 4px rgba(0,0,0,0.05);}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stAppDeployButton {display: none;}
    .stToolbarActions {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# CONTROLE DE ACESSO CENTRALIZADO
# ---------------------------------------------------------
if "autenticado" not in st.session_state:
    st.session_state["autenticado"] = False

if not st.session_state["autenticado"]:
    col_esq, col_centro, col_dir = st.columns([1, 1.2, 1])
    with col_centro:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("### 🔐 Acesso Restrito | Painel Executivo")
        st.caption("Insira o código de acesso exclusivo enviado para visualizar a demonstração.")
        senha = st.text_input("Código de acesso:", type="password", placeholder="Digite a chave aqui...")
        if st.button("Acessar Painel", type="primary", use_container_width=True):
            if senha == st.secrets.get("SENHA_DEMO", "adobe2026"):
                st.session_state["autenticado"] = True
                st.rerun()
            else:
                st.error("Código incorreto. Verifique a chave enviada.")
    st.stop()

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
# 3. SIDEBAR COM FILTROS EXECUTIVOS (CLIENTE, PARCEIRO & NBA)
# ---------------------------------------------------------
st.sidebar.title("🅰️ Adobe VIP & Channel Ops")
st.sidebar.caption("Gestão de Carteira VIP, Parceiros & Blindagem ETLA")

parceiro_sel = st.sidebar.multiselect(
    "Parceiro / Canal:",
    options=df['Parceiro_Canal'].unique(),
    default=df['Parceiro_Canal'].unique()
)

cloud_sel = st.sidebar.multiselect(
    "Solução / Cloud VIP:",
    options=df['Cloud_Principal'].unique(),
    default=df['Cloud_Principal'].unique()
)

nba_sel = st.sidebar.multiselect(
    "Filtro Next Best Action:",
    options=df['Categoria_NBA'].unique(),
    default=df['Categoria_NBA'].unique()
)

df_filt = df[
    (df['Parceiro_Canal'].isin(parceiro_sel)) &
    (df['Cloud_Principal'].isin(cloud_sel)) &
    (df['Categoria_NBA'].isin(nba_sel))
]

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
    "🤝 2. Performance & Taxa de Renovação por Parceiro",
    "💰 3. Simulador de Blindagem VIP (ROI)",
    "🕸️ 4. Rede Parceiro × Cliente × Cloud (Graph Analytics)"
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


# --- ABA 3: SIMULADOR DE BLINDAGEM VIP + DONUT CHART ---
with tab3:
    st.subheader("💰 Simulador de Retenção & Blindagem de Carteira VIP")
    s1, s2 = st.columns(2)
    pct_blindagem_etla = s1.slider("% de contratos em risco ETLA retidos no VIP (3-Year Commit)", 10, 70, 35)
    pct_salvamento_churn = s2.slider("% de contratos em risco de churn recuperados com parceiro", 10, 50, 25)
    
    arr_blindado_etla = arr_risco_etla * (pct_blindagem_etla / 100)
    arr_salvo_churn = arr_risco_churn * (pct_salvamento_churn / 100)
    total_preservado = arr_blindado_etla + arr_salvo_churn
    
    col_m, col_d = st.columns([1.1, 1])
    with col_m:
        st.metric("ARR Mantido no VIP (Blindagem ETLA)", f"US$ {arr_blindado_etla:,.2f}")
        st.metric("ARR Salvo (Churn Evitado)", f"US$ {arr_salvo_churn:,.2f}")
        st.metric("Receita Total Protegida na Carteira VIP", f"US$ {total_preservado:,.2f}")
        
    with col_d:
        base_segura = max(arr_vip_total - arr_risco_etla - arr_risco_churn, 0)
        df_donut = pd.DataFrame({
            'Status_Carteira': ['Base VIP Estável', 'Blindado contra Migração ETLA', 'Salvo de Churn'],
            'Valor': [base_segura, arr_blindado_etla, arr_salvo_churn]
        })
        fig_donut = px.pie(
            df_donut,
            values='Valor',
            names='Status_Carteira',
            hole=0.55,
            title="Composição da Carteira VIP Protegida (USD)",
            color='Status_Carteira',
            color_discrete_map={
                'Base VIP Estável': '#cbd5e1',
                'Blindado contra Migração ETLA': '#f59e0b',
                'Salvo de Churn': '#16a34a'
            }
        )
        fig_donut.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_donut, use_container_width=True)

# --- ABA 4: REDE PARCEIRO X CLIENTE X CLOUD ---
with tab4:
    st.subheader("🕸️ Ecossistema VIP: Parceiros × Top Contas × Nuvens Adobe")
    st.markdown("Visualização em grafos das **Top 25 Contas VIP**. Nós **laranjas** são os Parceiros; nós **vermelhos** são as Clouds Adobe; pontos **amarelos** são contas com **alto risco de migrar para ETLA**; pontos **verdes** são contas prontas para expansão.")

    top_net = df_filt.sort_values('ARR_VIP_USD', ascending=False).head(25)
    
    G = nx.Graph()
    for _, row in top_net.iterrows():
        parc = row['Parceiro_Canal']
        cloud = row['Cloud_Principal']
        conta = row['Conta_Cliente']
        
        G.add_node(parc, tipo='Parceiro Canal', size=28, color='#ea580c')
        G.add_node(cloud, tipo='Adobe Cloud', size=34, color='#fa0f00')
        
        if row['Risco_Migracao_ETLA_Pct'] >= 70:
            cor_conta = '#eab308' # Amarelo = Alerta ETLA
        elif row['Prob_Renovacao_VIP_Pct'] >= 75:
            cor_conta = '#16a34a' # Verde = Saudável / Expansão
        else:
            cor_conta = '#64748b'
            
        G.add_node(conta, tipo='Cliente VIP', size=16, color=cor_conta)
        G.add_edge(parc, conta)
        G.add_edge(conta, cloud)

    if len(G.nodes) > 0:
        pos = nx.spring_layout(G, k=0.70, seed=42)
        
        edge_x, edge_y = [], []
        for u, v in G.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1, color='#cbd5e1'),
            hoverinfo='none',
            mode='lines'
        )

        node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
        for node, attr in G.nodes(data=True):
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_text.append(f"<b>{node}</b><br>Papel: {attr['tipo']}<br>Conexões: {G.degree[node]}")
            node_color.append(attr['color'])
            node_size.append(attr['size'])

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            text=[n if G.nodes[n]['tipo'] != 'Cliente VIP' else '' for n in G.nodes()],
            textposition="top center",
            hovertext=node_text,
            hoverinfo='text',
            marker=dict(color=node_color, size=node_size, line=dict(width=2, color='white'))
        )

        fig_net = go.Figure(
            data=[edge_trace, node_trace],
            layout=go.Layout(
                title="Rede VIP: Clouds (Vermelho) • Parceiros (Laranja) • Risco ETLA (Amarelo) • VIP Saudável (Verde)",
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20, l=5, r=5, t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                height=560
            )
        )
        st.plotly_chart(fig_net, use_container_width=True)
        st.info("🧠 **Como a Larissa usa este grafo:** Permite enxergar rapidamente quais parceiros concentram os pontos **amarelos** (grandes contas VIP prestes a migrar para ETLA) para montar um plano de ação conjunto de retenção antes do vencimento.")
    else:
        st.warning("Selecione ao menos um filtro na barra lateral para visualizar a rede.")

                
