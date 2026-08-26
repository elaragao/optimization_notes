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


<!----------- New Section ----------->
# Linear Regression

Tendo definido o que é uma função de custo, esta seção apresenta o primeiro modelo ao qual ela será aplicada: a **Regressão Linear** (_Linear Regression_). Sua equação simplificada pode ser vista como:

```math
\hat{y} = \alpha + \beta X
```
<details>

<summary>Equation terms</summary>

- $\hat{y}$: É o valor predito.
- $\alpha$: É o valor constante que representa onde a linha intercepta o eixo vertical (eixo y), termo de interceptação, ou coeficiente linear.
- $\beta$: É o **Coeficiente Angular**, a inclinação.
- $X$: É a variável independente.
  
</details>


Em termos gerais, o modelo linear faz previsões calculando uma soma ponderada das _features_ de entrada, mais uma constante chamada de *bias* (também chamado de termo de intercepto). Essa representação simplificada funciona bem para uma única variável, mas se torna difícil de escrever manualmente conforme o número de *features* cresce. Por isso, é comum generalizá-la para múltiplas variáveis:


```math
\hat{y} = \theta_{0} + \theta_{1} x_{1} + \theta_{2} x_{2} + ... + \theta_{n} x_{n} 
```
<details>
<summary>Equation terms</summary>

- $\hat{y}$: É o valor predito.
- $\theta_{n}$: São os parâmetros do modelo (Pesos, ou _Weights_). $\theta_{0}$ é o bias (ou termo de interceptação) e $\theta_{1}$ até $\theta_{n}$ são pesos associados com cada uma das _features_.
- $x_{n}$: São os input Features das instâncias.
  
</details>

Mesmo essa forma generalizada ainda é pouco prática de manipular matematicamente à medida que $n$ cresce. Por isso, costuma-se representá-la de forma ainda mais concisa, através da forma vetorizada:

```math
\hat{y} = h_{\theta}(x) = \theta \cdot \textbf{x}

```


<details>
<summary>Equation terms</summary>

- $h_{\theta}$: é a função de hipótese, utilizando os parâmetros do modelo $\theta$.
- $\theta$: é o **vetor de parâmetros do modelo**, contendo o termo de bias $\theta_{0}$ e os pesos das features $\theta_{1}$ a $\theta_{n}$.
- $x$: é o **vetor de características da instância**, contendo $x_{0}$ a $x_{n}$, com $x_{0}$ sempre igual a 1.

</details>



> [!NOTE]
> $\theta \cdot x$: é o **produto escalar** dos vetores $\theta$ e $x$, que é igual a $\theta_{0} + \theta_{1} x_{1} + \theta_{2} x_{2} + ... + \theta_{n} x_{n}$


Como visto na seção anterior, é necessário utilizar uma função de custo para avaliar o quão bem o modelo performou. Neste caso, será utilizado o MSE. A equação abaixo demonstra a regressão linear usando a hipótese $h_{\theta}$ no conjunto de treinamento $X$:


```math

MSE(X, h_{\theta}) = \frac{1}{m} \sum^{m}_{i = 1} (\theta^{T}x^{i} - y^{i})^{2}

```


## The Normal Equation

Uma forma de encontrar o valor de $\theta$ que minimiza o MSE é através dos Mínimos Quadrados Ordinários, ou, _Normal Equation_. Trata-se de uma solução **analítica e direta**: ao invés de se aproximar do valor ótimo passo a passo, ela é obtida derivando a função de custo em relação a $\theta$ e igualando o resultado a zero, chegando diretamente ao ponto de mínimo.

```math

\hat{\theta} = (X^{T}X)^{-1} X^{T} y

```
<details>
<summary>Equation terms</summary>

- $\hat{\theta}$: é o valor de $\theta$ que minimiza a Função de Custo
- $y$: é o **vetor de alvo** contendo de $y^{(1)}$ a $y^{(m)}$. É o vetor de resultados reais, ou o "gabarito".

</details>



Escrito em formato de código:

```python
from sklearn.preprocessing import add_dummy_feature

X_b = add_dummy_feature(X) # add x0 = 1 to each instance
theta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
```

> [!TIP]
> Caso A e B sejam ambos arrays do NumPy, a operação `A @ B` é equivalente a `np.matmul(A, B)`.

Portanto, a maneira de prever um valor usando essas equações seria:

```python
X_new = np.array([[0], [2]])
X_new_b = add_dummy_feature(X_new) # add x0 = 1 to each instance
y_predict = X_new_b @ theta_best
y_predict

```

Da mesma forma, pode ser calculado utilizando a biblioteca SciKit-Learn.

```python
from sklearn.linear_model import LinearRegression

lin_reg = LinearRegression()
lin_reg.fit(X, y)
lin_reg.intercept_, lin_reg.coef_
lin_reg.predict(X_new)
```

## Computational Complexity

A complexidade computacional da _Normal Equation_ não é uniforme: ela varia dependendo se estamos falando do número de *features* ($n$) ou do número de instâncias ($m$).

- Em relação ao **número de features** ($n$), a complexidade fica entre $O(n^2)$ e $O(n^3)$, dependendo da implementação usada para a inversão da matriz $X^TX$ (uma matriz de dimensão $(n+1) \times (n+1)$). Isso significa que, se o número de *features* dobrar, o tempo de cálculo pode aumentar entre 4x e 8x — tornando esse método **muito lento para problemas com um grande número de variáveis**.
- Em relação ao **número de instâncias** ($m$), a complexidade é **linear** ($O(m)$), ou seja, dobrar o número de amostras dobra o tempo de execução, mas o método continua lidando bem com conjuntos de dados grandes, desde que caibam na memória.

> [!NOTE]
> Por essa característica, a Normal Equation é uma boa escolha quando o número de *features* é relativamente pequeno (até algumas centenas ou milhares), mas se torna impraticável quando esse número cresce muito. Nesses casos, é necessário recorrer a métodos iterativos, como o *Gradient Descent*, que serão vistos a seguir.






# Extra Section
Aqui vou incluir algumas referências de livros, e links interessantes para estudo, caso o tópico tanto de otimização quanto de ML interesse aos leitores:
- [FreeCodeCamp](https://www.freecodecamp.org/news/hyperparameter-optimization-techniques-machine-learning/): FreeCodeCamp é um site que contém diversos materiais gratuitos para programação, assim como extensas listas de vídeo no Youtube. Não conferi muitos materiais, mas as explicações e demonstrações para PyTorch são excelentes. O link incluso contém exemplos de bibliotecas de otimização bastante usadas na academia e na industria.
- [StatQuest](https://www.youtube.com/c/joshstarmer): Canal no YouTube dedicado ao tópico de Machine Learning e Estatística. Explicações muito bem elaboradas para pessoas com diferentes níveis de conhecimento tanto em matemática quanto em programação.
- [Téo Calvo](https://www.youtube.com/@teomewhy): Canal no YouTube brasileiro dedicado a instrução e explicação de programação com focos em diferentes linguagens.
- Hands-On Machine Learning with Scikit-Learn, Keras, and Tensorflow: Concepts, Tools, and Techniques to Build Intelligent Systems - Aurélien Géron: Livro bastante conceituado no estudo de Machine Learning, equilibrando muito bem a explicação da programação e da matemática utilizadas em cada operação. Excelente material para iniciantes da área. 
