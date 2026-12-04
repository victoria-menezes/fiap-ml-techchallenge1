# Proposta de Valor
> - A instituição observou um acréscimo na taxa de churn de seus clientes, e deseja uma ferramenta de Machine Learning para reduzir o número de cancelamentos;
> - O modelo estará disponibilizado via uma API que será utilizada pelo time de CRM, que desenvolverá estratégias para a prevenção do churn;

# Stakeholders
> - Board executivo (cliente), time de retenção e marketing (usuários), serviço de suporte ao consumidor (usuários), time de dados e machine learning (engenheiros), financeiro (validação ROI), jurídico (privacidade e compliance);

# Coleção e Fontes de Dados
> - Os dados derivam exclusivamente da base Telco Customer Churn IBM, simulando os dados de uma operadora real. Os dados foram disponibilizados na plataforma [Kaggle](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset);
> - Temos +7.000 registros, e os registros são desbalanceados (26.5% / 73.5% churn / não churn);

# Métricas de negócio
> - O objetivo é reduzir em 10% a taxa de churn trimestral, identificando clientes em risco com antecedência para ações de retenção;

# Prediction Task
> - Prever o churn futuro de clientes com base em suas informações atuais de comportamento;
> - Classificação binária (0 ou 1);

# Impacto
> - O custo para manter um cliente (via cupons, etc) é menor do que o custo de perder um cliente, portanto o impacto de um falso positivo é menor do que um falso negativo;
> - Ainda assim, o custo é existente; portanto, exigiremos um `precision` mínimo para limitar o custo de falsos positivos;

# Métricas Técnicas
> - O modelo priorizará maximizar a captação de clientes que farão churn (`recall >= 0.8`), tolerando falsos positivos desde que `precision >= 0.5`;
> - Os modelos serão selecionados primariamente por sua `precisão média (average_precision, AUC-PR)`. O modelo com melhor `AUC-PR` é escolhido, e seu `threshold` é ajustado para obedecer os requerimentos de `recall` e `precision` no conjunto de teste;
> - Também será avaliada a métrica `AUC-ROC` para uma análise secundária;
> - Não utilizaremos `accuracy` devido ao desbalanceamento de classes;
> - Os modelos são avaliados via um `cross-validation` estratificado, visando obter estimativas robustas e minimizar o risco de overfitting;
> - A `SEED` utilizada é `4586`;

# Decisions
> - Oferecimento de descontos, cupons e outros incentivos para o cliente em risco de churn;
> - Outras estratégias poderão ser desenvolvidas pelo time de CRM;

# Predições
> - As predições serão feitas em agrupamentos em um período a ser definido pelo time de CRM;
> - A recomendação inicial é de que as predições sejam feitas semanalmente, com o time de CRM utilizando o endpoint `/predict` em loop para processar o grupo;
> - O modelo não demanda poder computacional elevado;

# Modelos
> - Serão testados 3 (três) modelos: `LogisticRegression`, `RandomForestClassifier` e `MLPClassifier`, todos modelos classificadores disponíveis via a biblioteca `sklearn`;
> - O modelo com melhor performance será salvo e utilizado;

# Features
> - Os dados utilizados na predição serão:
> `Tenure Months`, `Monthly Charges`, `Internet Service`, `Contract`, `Payment Method`, `Partner`, `Dependents`, `Paperless Billing`, `Online Security`,`Online Backup`, `Device Protection`, `Tech Support`

# Monitoramento
> - Assim que completo, a performance do modelo em casos reais será avaliada em todos os registros inéditos da empresa desde o último treinamento, a cada 500 novos registros de churn obtidos, e o modelo deverá ser retreinado quando seu `recall` cai abaixo de `0.7`, ou seu `precision` cai abaixo de `0.40`;
> - A EDA deverá ser refeita a cada 6 meses, atentando-se a mudanças na população de dados;
> - O modelo deverá passar por retreinamento trimestral, independente de suas métricas;
> - Todos os retreinamentos devem manter os targets iniciais de `recall >= 0.8` e `precision >= 0.5`;
> - Se o novo modelo não obter resultados satisfatórios, o time de desenvolvimento deverá ser acionado para uma análise mais profunda;

# Riscos e limitações
> - Dados com potencial de leakage foram descartados (`Churn Score`, `Churn Label`, `Churn Reason` e `CLTV`);
> - Dados sensíveis e sem benefício significante foram descartados (`Gender`,  `Senior Citizen`);
> - Os dados de treino devem sempre obedecer as demandas da LGPD;
> - O modelo terá sua performance garantida apenas dentro da região geográfica abrangida na base de dados;
> - O modelo terá sua performance garantida apenas com clientes dessa instituição;