# O que é Otimização?

**Otimização** é o processo de encontrar os valores de determinados parâmetros que minimizam (ou maximizam) uma função. Em _Machine Learning_, esse conceito é a base de praticamente todo o processo de **treinamento de um modelo**.

Pensando em um caso como Regressão Linear, quando um modelo faz uma previsão $\hat{y}$, é necessário medir o quão distante essa previsão está do valor real $y$. Essa medida de erro é chamada de **Função de Custo** (ou Função de Perda, _Loss Function_), e o objetivo do treinamento é **ajustar os parâmetros do modelo** ($\theta$) para que essa função de custo seja a menor possível.

Ou seja, treinar um modelo nada mais é do que resolver um problema de otimização: encontrar o vetor $\theta$ que minimiza o erro entre as previsões e os valores reais.

Existem, basicamente, duas abordagens para resolver esse problema:

- **Métodos analíticos (forma fechada)**: calculam diretamente o valor ótimo de $\theta$ através de uma equação, sem precisar de iterações. Um exemplo é a *Normal Equation*, vista mais adiante.
- **Métodos iterativos**: ajustam os parâmetros aos poucos, passo a passo, até convergirem para um valor que minimize (ou aproxime o mínimo) da função de custo. O principal exemplo é o *Gradient Descent* e suas variações.

> [!NOTE]
> A escolha entre um método analítico e um iterativo depende, entre outros fatores, do tamanho do conjunto de dados e do número de *features* (variáveis) do problema. Métodos analíticos podem se tornar computacionalmente caros conforme o número de *features* cresce, enquanto os métodos iterativos tendem a escalar melhor.

<details>
<summary>Resumo do que vem a seguir</summary>

- Como medir o erro de um modelo através de uma função de custo (**MSE**)
- Como calcular o valor ótimo de $\theta$ de forma direta (**Normal Equation**)
- Como calcular esse valor de forma iterativa (**Gradient Descent** e variações)

</details>

<!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção -->

# Função de Custo

Para que um modelo possa ser otimizado, é necessário ter uma forma de **quantificar o erro** entre o valor previsto $\hat{y}$ e o valor real $y$. Essa quantificação é feita através de uma **Função de Custo** (*Cost Function*), também chamada de **Função de Perda** (*Loss Function*).

Existem diversas funções de custo possíveis, cada uma mais adequada a um tipo de problema. Neste material, a função utilizada será o **MSE** (*Mean Squared Error*, ou Erro Quadrático Médio), amplamente usada em problemas de regressão.

```math
MSE(X, h_{\theta}) = \frac{1}{m} \sum^{m}_{i = 1} (\theta^{T}x^{i} - y^{i})^{2}
```

<details>
<summary>Equation terms</summary>

- $m$: é o número de instâncias (amostras) no conjunto de dados.
- $\theta^{T}x^{i}$: é a previsão do modelo para a instância $i$ (equivalente a $\hat{y}^{(i)}$).
- $y^{i}$: é o valor real da instância $i$.

</details>

**Por que elevar ao quadrado?**
- **Evita o cancelamento de erros**: se o erro fosse apenas $(\hat{y} - y)$, um erro positivo poderia se cancelar com um erro negativo ao somar todas as instâncias, mascarando o desempenho real do modelo.
- **Penaliza erros grandes com mais intensidade**: como o erro é elevado ao quadrado, um erro de 4 unidades pesa 16 vezes mais que um erro de 1 unidade, e não apenas 4 vezes mais. Isso faz com que o modelo priorize corrigir os erros mais graves.
- **É diferenciável**: por ser uma função suave (sem "quinas"), é possível calcular sua derivada em qualquer ponto — o que é essencial para métodos como o *Gradient Descent*, que dependem do gradiente da função de custo para saber em qual direção ajustar os parâmetros.

> [!NOTE]
> O MSE não é a única função de custo possível. Outra métrica comum é o **MAE** (*Mean Absolute Error*), que usa o valor absoluto do erro em vez do quadrado. O MAE é menos sensível a *outliers* (valores muito fora do padrão), mas não é diferenciavel no ponto zero, o que dificulta seu uso em alguns métodos de otimização. Neste material, o foco será o MSE.

Com a função de custo definida, o problema de otimização passa a ser bem concreto: **encontrar o valor de $\theta$ que minimiza $MSE(\theta)$**. As próximas seções mostram duas formas de resolver isso — uma analítica (*Normal Equation*) e uma iterativa (*Gradient Descent*).
