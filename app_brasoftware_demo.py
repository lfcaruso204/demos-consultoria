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
    page_title="Brasoftware Solutions Intelligence | LF Consulting",
    page_icon="🔷",
    layout="wide"
)

def carregar_img_base64(caminho_arquivo):
    caminho = Path(__file__).parent / caminho_arquivo
    if caminho.exists():
        return base64.b64encode(caminho.read_bytes()).decode()
    return None

logo_lf_b64 = carregar_img_base64("lf_logo.png")
logo_bsft_b64 = carregar_img_base64("brasoftware_logo.png")

st.markdown("""
    <style>
    .main {background-color: #f8fafc;}
    .stMetric {background-color: #ffffff; padding: 15px; border-radius: 8px; border-left: 4px solid #003366; box-shadow: 0 2px 4px rgba(0,0,0,0.05);}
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
        border-bottom: 3px solid #003366;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        margin-bottom: 18px;
    }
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
        st.markdown("<br>", unsafe_allow_html=True)
        if logo_lf_b64:
            logo_dir_html = f'<span style="color:#cbd5e1; font-size:22px;">|</span><img src="data:image/png;base64,{logo_bsft_b64}" style="height:34px;">' if logo_bsft_b64 else ""
            st.markdown(f"""
                <div style="display:flex; justify-content:center; gap:20px; align-items:center; margin-bottom:20px; padding:12px; background:#fff; border-radius:8px;">
                    <img src="data:image/png;base64,{logo_lf_b64}" style="height:42px;">
                    {logo_dir_html}
                </div>
            """, unsafe_allow_html=True)
        st.markdown("### 🔐 Acesso Restrito | Painel Executivo Brasoftware")
        st.caption("Insira o código de acesso exclusivo enviado pela LF Consulting para visualizar a demonstração.")

        with st.form("form_login_bsft"):
            senha = st.text_input("Código de acesso:", type="password", placeholder="Digite a chave aqui...")
            submit = st.form_submit_button("Acessar Painel", type="primary", use_container_width=True)

            if submit:
                senha_correta = str(st.secrets.get("SENHA_DEMO", "brasoft2026")).strip()
                if senha.strip() == senha_correta:
                    st.session_state["autenticado"] = True
                    st.rerun()
                else:
                    st.error("Código incorreto. Verifique a chave enviada.")
    st.stop()


# ---------------------------------------------------------
# CABEÇALHO CORPORATIVO (LF CONSULTING x BRASOFTWARE)
# ---------------------------------------------------------
if logo_lf_b64:
    logo_cliente_html = f'<img src="data:image/png;base64,{logo_bsft_b64}" style="height:36px;">' if logo_bsft_b64 else '<span style="color:#003366; font-weight:700; font-size:18px;">BRASOFTWARE</span>'
    st.markdown(f"""
        <div class="header-logos">
            <div style="display:flex; align-items:center; gap:14px;">
                <img src="data:image/png;base64,{logo_lf_b64}" style="height:44px;">
                <span style="color:#64748b; font-size:13px; border-left:1px solid #cbd5e1; padding-left:12px;">
                    Data Science Customized Console
                </span>
            </div>
            <div>
                {logo_cliente_html}
            </div>
        </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# 1. BASE SINTÉTICA CONTEXTUALIZADA (BRASOFTWARE / CSP & SOLUÇÕES)
# ---------------------------------------------------------
@st.cache_data
def gerar_dados_brasoftware(n_registros=600):
    np.random.seed(108)
    
    prefixos = [
        "Grupo", "Companhia", "Empresas", "Corporação", "Holding",
        "Indústrias", "Construtora", "Banco", "Rede", "Laboratórios",
        "Logística", "Energia", "Telecom", "Varejo", "Seguradora"
    ]
    nucleos = [
        "Júpiter", "Saturno", "Órion", "Andrômeda", "Vega", "Altair",
        "Sirius", "Antares", "Centauro", "Fênix", "Atlas", "Titã",
        "Netuno", "Mercúrio", "Apolo", "Polaris", "Horizonte", "Vértice",
        "Ômega", "Delta", "Nexus", "Helios", "Cassiopeia", "Pégaso"
    ]
    sufixos = ["S/A", "Ltda", "Brasil", "Global", "Tech", "Participações"]
    
    nomes_contas = [
        f"{prefixos[i % len(prefixos)]} {nucleos[(i * 7) % len(nucleos)]} {sufixos[(i * 3) % len(sufixos)]} ({300+i})"
        for i in range(n_registros)
    ]

    solucoes_base = [
        'Microsoft 365 / CSP',
        'Microsoft Azure',
        'Adobe Enterprise',
        'Autodesk AEC/MFG',
        'Cybersecurity (Check Point/Fortinet)',
        'Veritas / Citrix'
    ]
    celulas_comerciais = [
        'Célula Enterprise SP',
        'Célula Indústria & Manufatura',
        'Célula Serviços Financeiros',
        'Célula Governo & Educação',
        'Célula Middle Market / CSP'
    ]
    
    df = pd.DataFrame({
        'Conta_Cliente': nomes_contas,
        'Tecnologia_Atual': np.random.choice(solucoes_base, n_registros, p=[0.38, 0.18, 0.16, 0.12, 0.10, 0.06]),
        'Celula_Comercial': np.random.choice(celulas_comerciais, n_registros),
        'ARR_Licenciamento_BRL': np.round(np.random.lognormal(mean=10.8, sigma=0.75, size=n_registros), 2),
        'Seats_Ativos': np.random.randint(25, 800, n_registros),
        'Consumo_Cloud_Adocao_Pct': np.round(np.random.uniform(35, 100, n_registros), 1),
        'Possui_Servico_Gerenciado': np.random.binomial(1, 0.28, n_registros),
        'Usa_Copilot_IA': np.random.binomial(1, 0.30, n_registros),
        'Dias_Para_Renovacao_EA_CSP': np.random.randint(10, 210, n_registros),
        # Métricas de Processo (Comercial <-> Pré-Venda / Engenharia de Soluções)
        'SLA_Sizing_PreVenda_Dias': np.round(np.random.gamma(shape=2.3, scale=3.2, size=n_registros), 1),
        'Retrabalho_Escopo_Tecnico': np.random.binomial(1, 0.26, n_registros),
        'Tickets_Criticos_90d': np.random.poisson(lam=1.4, size=n_registros)
    })
    
    # Risco de Churn / Perda de Contrato CSP ou EA
    prob_churn = (
        0.48 * (1 - df['Consumo_Cloud_Adocao_Pct'] / 100) +
        0.18 * (1 - df['Possui_Servico_Gerenciado']) +
        0.16 * df['Retrabalho_Escopo_Tecnico'] +
        np.random.normal(0, 0.07, n_registros)
    )
    df['Churn_Historico'] = (prob_churn > 0.42).astype(int)
    
    # Propensão a Soluções Integradas / Serviços (margem alta)
    df['Score_Solucao_Integrada'] = np.clip(
        np.round(
            (df['Consumo_Cloud_Adocao_Pct'] * 0.55) +
            ((1 - df['Possui_Servico_Gerenciado']) * 25) +
            (np.log1p(df['Seats_Ativos']) * 2.5) +
            np.random.normal(0, 4, n_registros), 1
        ),
        15, 99
    )
    return df

df = gerar_dados_brasoftware()

# ---------------------------------------------------------
# 2. MODELO PREDITIVO (CHURN & PROPENSÃO A SERVIÇOS)
# ---------------------------------------------------------
@st.cache_resource
def treinar_modelo(data):
    features = [
        'ARR_Licenciamento_BRL', 'Seats_Ativos', 'Consumo_Cloud_Adocao_Pct',
        'Possui_Servico_Gerenciado', 'Usa_Copilot_IA',
        'SLA_Sizing_PreVenda_Dias', 'Retrabalho_Escopo_Tecnico'
    ]
    X = data[features]
    y = data['Churn_Historico']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    
    data['Risco_Churn_Pct'] = np.round(clf.predict_proba(X)[:, 1] * 100, 1)
    imp = pd.DataFrame({'Fator': features, 'Peso': clf.feature_importances_}).sort_values('Peso', ascending=True)
    return data, imp

df, importancias = treinar_modelo(df)

def definir_nba_brasoftware(row):
    if row['Risco_Churn_Pct'] >= 65:
        return (
            "🚨 Retenção: Assessment Técnico & FinOps",
            "Acionar Arquiteto de Soluções para revisar subutilização de licenças e evitar perda na renovação."
        )
    elif row['Score_Solucao_Integrada'] >= 78 and row['Possui_Servico_Gerenciado'] == 0:
        if 'Microsoft' in row['Tecnologia_Atual']:
            return (
                "💎 Expansão: Ofertar Cyber / Managed Services",
                "Propor camada de Cibersegurança (Check Point/Fortinet) + Serviços Gerenciados Azure/M365."
            )
        return (
            "💎 Expansão: Ofertar Cloud & Copilot",
            "Cruzar base instalada com Assessment de Microsoft Azure, Copilot ou Automação."
        )
    elif row['Usa_Copilot_IA'] == 0 and row['Consumo_Cloud_Adocao_Pct'] >= 70:
        return (
            "🚀 Upsell IA: Workshop Copilot / Firefly",
            "Base madura sem IA ativada: agendar PoC executiva de Copilot / IA Generativa."
        )
    return (
        "✅ Manutenção: Cadência Consultiva",
        "Manter acompanhamento trimestral de consumo (QBR) com Executivo de Contas."
    )

nba_df = pd.DataFrame(df.apply(definir_nba_brasoftware, axis=1).tolist(), index=df.index)
df['Categoria_NBA'] = nba_df.iloc[:, 0]
df['Next_Best_Action'] = nba_df.iloc[:, 1]

# ---------------------------------------------------------
# 3. SIDEBAR COM FILTROS DROPDOWN (VISÃO LIMPA)
# ---------------------------------------------------------
st.sidebar.title("Brasoftware | Soluções Integradas")
st.sidebar.caption("Painel de Inteligência Comercial & Pré-Venda")

tec_opcoes = ["Todos"] + sorted(df['Tecnologia_Atual'].unique().tolist())
tec_selecionada = st.sidebar.selectbox("Tecnologia / Fabricante Atual:", options=tec_opcoes, index=0)

celula_opcoes = ["Todos"] + sorted(df['Celula_Comercial'].unique().tolist())
celula_selecionada = st.sidebar.selectbox("Célula Comercial:", options=celula_opcoes, index=0)

nba_opcoes = ["Todos"] + sorted(df['Categoria_NBA'].unique().tolist())
nba_selecionada = st.sidebar.selectbox("Filtro Next Best Action:", options=nba_opcoes, index=0)

df_filt = df.copy()
if tec_selecionada != "Todos":
    df_filt = df_filt[df_filt['Tecnologia_Atual'] == tec_selecionada]
if celula_selecionada != "Todos":
    df_filt = df_filt[df_filt['Celula_Comercial'] == celula_selecionada]
if nba_selecionada != "Todos":
    df_filt = df_filt[df_filt['Categoria_NBA'] == nba_selecionada]

# ---------------------------------------------------------
# 4. KPIS DE NEGÓCIO (FOCO EM SERVIÇOS & RENTABILIDADE)
# ---------------------------------------------------------
st.title("🔷 Inteligência de Soluções Integradas, Expansão & Eficiência Pré-Venda")
st.markdown("**Proposta de Valor:** Converter clientes de licenciamento transacional em contratos de Soluções Integradas e Serviços Gerenciados, eliminando gargalos entre Comercial e Pré-Venda.")

c1, c2, c3, c4 = st.columns(4)
arr_total = df_filt['ARR_Licenciamento_BRL'].sum()
arr_risco = df_filt[df_filt['Risco_Churn_Pct'] >= 65]['ARR_Licenciamento_BRL'].sum()
pipeline_servicos = df_filt[(df_filt['Score_Solucao_Integrada'] >= 78) & (df_filt['Possui_Servico_Gerenciado'] == 0)]['ARR_Licenciamento_BRL'].sum() * 0.30
sla_prevenda = df_filt['SLA_Sizing_PreVenda_Dias'].mean() if len(df_filt) > 0 else 0

pct_risco = (arr_risco / arr_total * 100) if arr_total > 0 else 0

c1.metric("Carteira Sob Gestão (ARR)", f"R$ {arr_total/1e6:.2f} M")
c2.metric("ARR em Risco (EA / CSP)", f"R$ {arr_risco/1e6:.2f} M", delta=f"{pct_risco:.1f}% da base", delta_color="inverse")
c3.metric("Potencial Soluções Integradas", f"+ R$ {pipeline_servicos/1e6:.2f} M", delta="Contas só com licença básica")
c4.metric("SLA Médio Sizing Pré-Venda", f"{sla_prevenda:.1f} dias", delta="Meta Ágil: 3.0 dias", delta_color="inverse")

st.divider()

# ---------------------------------------------------------
# 5. ABAS EXECUTIVAS (4 ABAS COMPLETAS)
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 1. Conversão Licença → Soluções & Retenção",
    "⚙️ 2. Facilitação Comercial × Pré-Venda (Processos)",
    "💰 3. Simulador de Margem & Receita (ROI)",
    "🕸️ 4. Rede de Cross-Sell Tecnológico (Graph Analytics)"
])

# --- ABA 1 ---
with tab1:
    col_a, col_b = st.columns([1.4, 1])
    with col_a:
        fig_matriz = px.scatter(
            df_filt,
            x='Consumo_Cloud_Adocao_Pct',
            y='Score_Solucao_Integrada',
            size='ARR_Licenciamento_BRL',
            color='Tecnologia_Atual',
            hover_data=['Conta_Cliente', 'Celula_Comercial', 'Risco_Churn_Pct'],
            title="Matriz de Oportunidade: Adoção Técnica vs. Propensão a Soluções Integradas",
            labels={'Consumo_Cloud_Adocao_Pct': '% Adoção / Consumo Cloud', 'Score_Solucao_Integrada': 'Score Soluções Integradas'}
        )
        fig_matriz.add_vline(x=60, line_dash="dash", line_color="red", annotation_text="Risco Churn (<60%)")
        fig_matriz.add_hline(y=78, line_dash="dash", line_color="green", annotation_text="Alvo Serviços / Cyber")
        fig_matriz.add_hline(y=78, line_dash="dash", line_color="green", annotation_text="Alvo Serviços / Cyber")
        st.plotly_chart(fig_matriz, use_container_width=True)
        
    with col_b:
        fig_imp = px.bar(
            importancias, x='Peso', y='Fator', orientation='h',
            title="O que mais segura o contrato na Brasoftware?",
            color_discrete_sequence=['#003366']
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        st.info("💡 **Insight Estratégico:** Clientes que possuem ao menos 1 camada de **Serviço Gerenciado** ou **IA (Copilot)** têm retenção drasticamente superior aos que compram apenas licença pura.")

    st.subheader("🤖 Fila Prioritária com Next Best Action (Contas Anonimizadas)")
    prioridade = df_filt.sort_values('ARR_Licenciamento_BRL', ascending=False)
    st.dataframe(
        prioridade[['Conta_Cliente', 'Tecnologia_Atual', 'Celula_Comercial', 'ARR_Licenciamento_BRL', 'Risco_Churn_Pct', 'Score_Solucao_Integrada', 'Categoria_NBA', 'Next_Best_Action']].head(15),
        use_container_width=True
    )

# --- ABA 2 ---
with tab2:
    st.subheader("Onde a Esteira de Soluções Integradas Perde Tempo?")
    p1, p2 = st.columns(2)
    with p1:
        cel_perf = df_filt.groupby('Celula_Comercial').agg(
            SLA_Dias=('SLA_Sizing_PreVenda_Dias', 'mean'),
            Retrabalho_Pct=('Retrabalho_Escopo_Tecnico', lambda x: x.mean()*100)
        ).reset_index()
        fig_c = px.bar(
            cel_perf.sort_values('SLA_Dias', ascending=False),
            x='Celula_Comercial', y='SLA_Dias', color='Retrabalho_Pct',
            title="SLA de Desenho Técnico por Célula (Cor = % Retrabalho de Escopo)",
            labels={'SLA_Dias': 'Dias para Proposta Técnica', 'Retrabalho_Pct': '% Ida e Volta Comercial/Pré-Venda'}
        )
        st.plotly_chart(fig_c, use_container_width=True)
        
    with p2:
        tec_perf = df_filt.groupby('Tecnologia_Atual')['SLA_Sizing_PreVenda_Dias'].mean().reset_index()
        fig_bu = px.bar(
            tec_perf.sort_values('SLA_Sizing_PreVenda_Dias', ascending=False),
            x='Tecnologia_Atual', y='SLA_Sizing_PreVenda_Dias',
            title="Complexidade Média de Fechamento por Torre Tecnológica (Dias)",
            color_discrete_sequence=['#e11d48']
        )
        st.plotly_chart(fig_bu, use_container_width=True)
        
    st.warning("⚙️ **Facilitação de Processos:** Padronizar o *handoff* (passagem de bastão) entre Executivo de Contas e Arquitetura de Soluções elimina idas e vindas de escopo e acelera o fechamento de projetos complexos.")

# --- ABA 3 (SIMULADOR + DONUT CHART) ---
with tab3:
    st.subheader("Simulador de Ganho de Receita & Serviços para a Gerência")
    s1, s2 = st.columns(2)
    rec_churn = s1.slider("% de ARR em risco retido via Assessment Técnico", 5, 40, 15)
    conv_servicos = s2.slider("% de conversão da base de licenças para Soluções Integradas", 5, 35, 14)
    
    ganho_retencao = arr_risco * (rec_churn / 100)
    ganho_servicos = (df_filt[(df_filt['Score_Solucao_Integrada'] >= 78) & (df_filt['Possui_Servico_Gerenciado'] == 0)]['ARR_Licenciamento_BRL'].sum() * 0.30) * (conv_servicos / 100)
    impacto_total = ganho_retencao + ganho_servicos
    
    col_m, col_d = st.columns([1.1, 1])
    with col_m:
        st.metric("ARR Protegido (Renovações EA/CSP)", f"R$ {ganho_retencao:,.2f}")
        st.metric("Nova Receita em Soluções & Serviços", f"R$ {ganho_servicos:,.2f}")
        st.metric("Impacto Total Direto no Resultado", f"R$ {impacto_total:,.2f}")
        
    with col_d:
        df_donut = pd.DataFrame({
            'Categoria': ['Carteira Orgânica Mantida', 'ARR Protegido (Anti-Churn)', 'Nova Receita (Soluções Integradas)'],
            'Valor': [max(arr_total - arr_risco, 0), ganho_retencao, ganho_servicos]
        })
        fig_donut = px.pie(
            df_donut,
            values='Valor',
            names='Categoria',
            hole=0.55,
            title="Composição de Receita Projetada",
            color='Categoria',
            color_discrete_map={
                'Carteira Orgânica Mantida': '#cbd5e1',
                'ARR Protegido (Anti-Churn)': '#0369a1',
                'Nova Receita (Soluções Integradas)': '#059669'
            }
        )
        fig_donut.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_donut, use_container_width=True)

# --- ABA 4 (REDE DE CROSS-SELL TECNOLÓGICO) ---
with tab4:
    st.subheader("🕸️ Rede de Cross-Sell Tecnológico: Torres de Solução × Células × Contas")
    st.markdown("Visualização em grafos das **Top 25 Contas**. Linhas **sólidas** mostram a tecnologia atual; linhas **tracejadas verdes** indicam a ponte de *Cross-Sell* recomendada pelo modelo.")

    top_contas = df_filt.sort_values('ARR_Licenciamento_BRL', ascending=False).head(25)
    
    G = nx.Graph()
    cross_edges = []
    
    for _, row in top_contas.iterrows():
        celula = row['Celula_Comercial']
        tec = row['Tecnologia_Atual']
        conta = row['Conta_Cliente']
        
        G.add_node(celula, tipo='Célula Comercial', size=26, color='#f59e0b')
        G.add_node(tec, tipo='Tecnologia', size=34, color='#003366')
        is_target = row['Score_Solucao_Integrada'] >= 78 and row['Possui_Servico_Gerenciado'] == 0
        G.add_node(conta, tipo='Cliente', size=16, color='#059669' if is_target else '#64748b')
        
        G.add_edge(celula, conta)
        G.add_edge(conta, tec)
        
        if is_target:
            tec_destino = 'Cybersecurity (Check Point/Fortinet)' if 'Microsoft' in tec else 'Microsoft Azure'
            if tec_destino in G.nodes:
                cross_edges.append((conta, tec_destino))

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
        
        cross_x, cross_y = [], []
        for u, v in cross_edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            cross_x.extend([x0, x1, None])
            cross_y.extend([y0, y1, None])
            
        cross_trace = go.Scatter(
            x=cross_x, y=cross_y,
            line=dict(width=1.8, color='#059669', dash='dash'),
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
            text=[n if G.nodes[n]['tipo'] != 'Cliente' else '' for n in G.nodes()],
            textposition="top center",
            hovertext=node_text,
            hoverinfo='text',
            marker=dict(color=node_color, size=node_size, line=dict(width=2, color='white'))
        )

        fig_net = go.Figure(
            data=[edge_trace, cross_trace, node_trace],
            layout=go.Layout(
                title="Ecossistema Brasoftware: Torres Tecnológicas (Azul) • Células (Laranja) • Contas Alvo (Verde) • Pontes Cross-Sell (Tracejado Verde)",
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20, l=5, r=5, t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                height=560
            )
        )
        st.plotly_chart(fig_net, use_container_width=True)
        st.info("🧠 **Como ler o Grafo:** As linhas **tracejadas verdes** mostram oportunidades imediatas de *Cross-Sell* — contas que já possuem contrato ativo em uma torre (ex.: Microsoft 365) e têm perfil técnico ideal para absorver Cybersecurity ou Azure com apoio da mesma célula comercial.")
    else:
        st.warning("Selecione ao menos um filtro na barra lateral para visualizar a rede.")

