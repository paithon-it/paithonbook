---
titolo_ricerca: "Robotica e AI: un corpo che decide come muoversi"
descrizione: "Come robotica e intelligenza artificiale lavorano insieme: la
  prima progetta il corpo, la seconda decide come muoverlo, dal rover su Marte
  al magazzino."
---
# Robotica e AI

Un rover su Marte sceglie da solo dove appoggiare le ruote fra le rocce, un
braccio meccanico riconosce il pacco da afferrare, e in un magazzino decine di
carrelli si incrociano senza toccarsi. In tutti e tre i casi c'è un corpo che
si muove e un sistema che decide come muoverlo. La robotica progetta il corpo,
cioè la meccanica, i sensori e i motori, mentre l'intelligenza artificiale si
occupa del sistema che decide. In un robot moderno, però, le due parti si
sviluppano insieme, e per vedere, riconoscere e decidere si usano in gran
parte tecniche di AI.

Un **robot**, in generale, è una macchina che percepisce l'ambiente fisico con
i sensori e agisce su di esso attraverso gli **attuatori**, cioè le parti che
si muovono: motori, ruote, bracci, pinze. Il compito della robotica è far
muovere queste parti nel modo voluto e dosare la forza con cui toccano gli
oggetti.

La definizione non vale solo per gli «umanoidi», cioè i robot con sembianze
umane: sono robot anche i bracci meccanici delle catene di montaggio, i *rover*
che esplorano Marte e gli aspirapolvere che girano per casa. Per essere un
robot basta percepire e agire, e non serve nemmeno spostarsi: il braccio di
una catena di montaggio ha la base fissa e muove soltanto le articolazioni,
eppure è un robot a tutti gli effetti.

La norma internazionale ISO 8373 (edizione 2021), che fissa il vocabolario
della robotica, dà invece una definizione più stretta. Per la norma un robot è
un meccanismo che, comandato da un programma, si sposta, maneggia oggetti o
porta qualcosa in un punto preciso. Deve anche farlo con un certo grado di
autonomia, cioè decidendo da sé in base a ciò che percepisce. Con questa
definizione resta fuori la lavatrice, che pure percepisce (il carico, la
temperatura) e agisce (apre la valvola, ferma il cestello).

Qui adottiamo lo schema più largo, percepire e agire, e in questo schema la
lavatrice è un robot. Resta però fuori dalla definizione pratica di AI, quella
dei {doc}`compiti per cui nessuno sa scrivere una ricetta
</Introduzione/overview>`: la ricetta per decidere quando fermare il
risciacquo esiste, ed è breve.

Un modo di ottenere il comportamento di un robot senza scriverlo a mano è il
reinforcement learning (apprendimento per rinforzo), già incontrato fra i tre
nomi {doc}`dell'apprendimento </Introduzione/overview>`. Il programma procede
per tentativi ed errori: agisce, riceve un punteggio numerico, detto
*ricompensa*, e modifica il proprio comportamento per ottenerne di più. È uno
dei metodi con cui oggi si insegna a un robot a camminare, ad afferrare
oggetti o a mantenere l'equilibrio. Quando questo apprendimento usa reti
neurali a molti strati, si parla di *deep reinforcement learning*.

`````{tab} Elementare
Un robot deve imparare a camminare, e nessun ingegnere gli spiega come piegare
le ginocchia: si stabilisce soltanto la regola del gioco, per esempio *un punto
per ogni secondo in cui resti in piedi*. Nei primi tentativi il robot cade
quasi subito, e ottiene $2$ punti, poi $3$, poi di nuovo $2$.

Ogni tentativo lascia una traccia: il robot annota che cosa ha fatto e quanti
punti ne ha ricavato. Quando li somma, dà a un punto ottenuto subito più peso
che a uno che arriverà fra dieci secondi, e quasi nessun peso ai punti molto
lontani nel tempo.

Il motivo è che un robot che non cadesse mai accumulerebbe infiniti punti, e
fra due prove che valgono entrambe infinito non si può scegliere. Se invece i
punti futuri pesano meno, anche una prova senza fine vale una somma finita, e
due prove si possono sempre confrontare.

Il robot non sceglie le mosse a colpo sicuro: le sorteggia, come se tirasse un
dado. Quale dado tira dipende dalla postura del corpo in quel momento:
sbilanciato in avanti, piegato su un ginocchio, in equilibrio. È però un dado
particolare, perché il risultato è la spinta da dare a un motore, e la spinta
può assumere qualunque valore fra il minimo e il massimo. Più che scegliere fra
poche mosse, quindi, il robot sorteggia quanta spinta dare a ciascun motore.

All'inizio i dadi non favoriscono ancora le mosse utili a camminare: la spinta
esce a caso, con le spinte piccole un po’ più frequenti di quelle forti.

Dopo ogni serie di prove il programma ritocca i dadi di pochissimo, e tutto
l'apprendimento sta in questi piccoli ritocchi. Nei dadi tirati in una prova
andata bene, il programma rende un po’ più probabile la mossa uscita; in quelli
tirati in una prova andata male, la rende un po’ meno probabile. Dopo migliaia
di ripetizioni i dadi favoriscono sempre di più le mosse che servono a
camminare, e il punteggio sale a $10$, poi a $50$, poi a $500$.

Resta il problema delle migliaia di cadute, che il robot vero non potrebbe
permettersi: si romperebbe alla decima. Per questo al suo posto cade una copia,
dentro una simulazione al computer: una specie di videogioco che riproduce
fedelmente il suo corpo.

La simulazione, però, non coincide del tutto con la realtà: il pavimento vero
è un po’ più scivoloso di quello simulato, i motori veri rispondono con un
leggero ritardo, e la camminata che nella copia era perfetta può far
inciampare il robot vero. Trasferire al robot di metallo ciò che la copia ha
imparato nel videogioco, senza perderne una parte, resta un problema aperto.
`````

`````{tab} Superiore
Nel formalismo dei due {doc}`capitoli sul reinforcement learning
</ReinforcementLearning/overview>`, un agente osserva lo stato $s_t$
dell'ambiente, sceglie un'azione $a_t$ secondo una policy $\pi(a \mid s)$ e
riceve una ricompensa $r_{t+1}$. L'obiettivo è trovare la policy che
massimizza il ritorno atteso $\mathbb{E}_{\pi}\!\left[\sum_{t=0}^{\infty}
\gamma^{\,t} r_{t+1}\right]$, dove la media è presa sulle traiettorie che la
policy $\pi$ genera e $\gamma \in [0, 1)$ è il fattore di sconto, che attenua
il peso delle ricompense future.

Se le ricompense sono limitate, $|r_t| \le r_{\max}$, lo sconto rende finita
la somma di infiniti termini: confrontandola con una serie geometrica si
ottiene $\left|\sum_{t \ge 0}\gamma^t r_{t+1}\right| \le r_{\max}/(1-\gamma)$.
Con $\gamma = 1$, invece, la somma può divergere.

Nella robotica, con azioni continue (le coppie ai motori), si usano i metodi a
gradiente di policy. In questi metodi la policy è una distribuzione
parametrica $\pi_\theta(a \mid s)$, tipicamente una gaussiana la cui media è
l'uscita di una rete neurale, e i parametri $\theta$ si aggiornano per ascesa
del gradiente del ritorno atteso
$J(\theta) = \mathbb{E}_{\pi_\theta}\big[\sum_t \gamma^{t} r_{t+1}\big]$.
Questo gradiente vale:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[\sum_{t}
\gamma^{\,t}\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t\right],
\qquad G_t = \sum_{k \ge t} \gamma^{\,k-t} r_{k+1},
$$

dove $G_t$ è il ritorno scontato dal passo $t$ in poi. La formula segue
dall'identità $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log
\pi_\theta$, che porta il gradiente dentro il valore atteso senza derivare
attraverso l'ambiente. Con questo aggiornamento le azioni seguite da un
ritorno alto diventano più probabili e le altre meno: su questa regola si basa
l'algoritmo REINFORCE {cite}`williams1992simple`. Nelle implementazioni il
fattore $\gamma^{\,t}$ si omette, e quindi la direzione che si segue non
coincide più esattamente con $\nabla_\theta J$.

La stima del gradiente ha però varianza alta, e per questo in pratica a $G_t$
si sottrae una *baseline* $b(s_t)$ che non dipende dall'azione. Di solito la
sottrazione riduce molto la varianza, e non introduce errore sistematico,
perché il gradiente del logaritmo della policy ha media nulla: $\mathbb{E}_{a
\sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a \mid s)] = \nabla_\theta \int
\pi_\theta(a \mid s)\,\mathrm{d}a = \nabla_\theta 1 = 0$.

L'addestramento avviene in simulazione, e il passaggio al robot fisico
(*sim-to-real*) resta un problema aperto.
`````

Gli elementi di questo problema hanno nomi precisi, che si ritrovano nei due
{doc}`capitoli sul reinforcement learning </ReinforcementLearning/overview>`.
Si chiama **agente** chi decide, in questo caso il robot che impara a
camminare, e **ambiente** tutto ciò con cui l'agente interagisce: il
pavimento, la gravità, la regola che assegna i punti. Lo **stato** $s_t$
descrive la situazione nell'istante in cui l'agente deve decidere, ad esempio
la postura del corpo e la velocità con cui il robot sta cadendo.

A questo punto l'agente sceglie un’**azione** $a_t$, cioè una mossa, e
l'ambiente risponde con la **ricompensa** (*reward*) $r_{t+1}$, il punteggio
di quell'azione, e con il nuovo stato $s_{t+1}$. La **policy** $\pi$, infine,
è la regola con cui l'agente sceglie l'azione in ogni stato, ed è ciò che il
robot deve imparare. La traduzione italiana sarebbe «politica», ma è
fuorviante, e anche nei testi italiani si scrive di solito *policy*.

La {numref}`fig-agente-ambiente` riunisce questi elementi. I pedici, cioè i
piccoli indici in basso a destra delle lettere, indicano soltanto l'istante:
$t$ è il passo in cui l'agente decide, $t+1$ quello subito dopo.

```{figure} ../figures/reinforcement-learning-agenti-stati-azioni.svg
:name: fig-agente-ambiente
:alt: "Anello fra due blocchi: l'agente invia un'azione all'ambiente; l'ambiente restituisce all'agente il nuovo stato e una ricompensa numerica, e il ciclo ricomincia. Nessun altro canale collega i due: tutto ciò che l'agente sa del mondo passa da stato e ricompensa."
:width: 88%

L'anello fra l'agente e l'ambiente: l'agente invia la sua azione, l'ambiente
risponde con il nuovo stato e con la ricompensa, e il ciclo ricomincia. Fra i
due non passa nient'altro.
```

Dall'ambiente all'agente passano soltanto il nuovo stato e un numero.
[Quel numero è l'unico giudizio che l'agente riceve sul proprio
operato]{.pt-matita}, e non porta con sé nessuna spiegazione, né l'indicazione
dell'azione giusta. Spesso, inoltre, arriva molte azioni dopo quella che lo ha
causato: il robot, ad esempio, cade adesso per un passo storto fatto tre
secondi fa.

Resta quindi da stabilire a quale azione, fra le tante, vada attribuito il
merito di un punteggio arrivato dopo. È il problema dell’**assegnazione del
credito** (*credit assignment*), una delle questioni centrali del
reinforcement learning.

Al di là dei robot, l'AI è entrata anche in campi lontani dal proprio: il
raffreddamento di un capannone pieno di computer, la lettura di un
elettrocardiogramma e un problema di biologia rimasto aperto per mezzo secolo.
La {doc}`Conclusione </Introduzione/conclusione>` racconta questi tre esempi.
