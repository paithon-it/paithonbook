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
sviluppano insieme, e per vedere, riconoscere e decidere si usano in gran parte
tecniche di AI.

Un **robot**, in generale, è una macchina che percepisce l'ambiente fisico con
i sensori e agisce su di esso attraverso gli **attuatori**, cioè i dispositivi,
come i motori, che muovono ruote, bracci e pinze. Il compito della robotica è
far muovere queste parti nel modo voluto e dosare la forza con cui l’**organo
terminale** (*end effector*), cioè la pinza o lo strumento all'estremità del
braccio, tocca oggetti e persone senza fare danni, anche in un ambiente non
controllato.

La definizione non vale solo per gli «umanoidi», cioè i robot con sembianze
umane: sono robot anche i bracci meccanici delle catene di montaggio, i *rover*
che esplorano Marte e gli aspirapolvere che girano per casa. Per essere un
robot basta percepire e agire, e non serve nemmeno spostarsi: il braccio di una
catena di montaggio ha la base fissa e muove soltanto le articolazioni. Si può
considerare un robot anche un'auto a guida autonoma, che percepisce la strada e
agisce su sterzo e freni.

La norma internazionale ISO 8373 (edizione 2021), che fissa il vocabolario
della robotica, dà invece una definizione più stretta: un robot è un meccanismo
che, comandato da un programma, si sposta, maneggia oggetti o porta qualcosa in
un punto preciso. Deve anche farlo con un certo grado di autonomia, cioè
decidendo da sé in base a ciò che percepisce. Con questa definizione resta
fuori la lavatrice: percepisce (il carico, la temperatura) e agisce (apre la
valvola, ferma il cestello), ma non fa nessuna di queste tre cose.

Qui adottiamo lo schema più largo, in cui anche la lavatrice è un robot, che
agisce seguendo una legge di controllo, cioè una regola scritta nel suo
programma. Non è però un esempio di AI, che in pratica riguarda i {doc}`compiti
per cui nessuno sa scrivere una ricetta </Introduzione/overview>`. Per la
lavatrice la ricetta esiste, e una sua istruzione può essere: «se l'acqua ha
raggiunto i $40$ gradi, spegni la resistenza».

Per camminare su un terreno qualunque, invece, la ricetta non esiste. Un modo
di ottenere questo comportamento è il **reinforcement learning** (apprendimento
per rinforzo), già incontrato fra i tre nomi {doc}`dell'apprendimento
</Introduzione/overview>`. Il programma procede per tentativi ed errori:
agisce, riceve un punteggio numerico, detto **ricompensa** (*reward*), e
modifica il proprio comportamento per ottenere una ricompensa complessiva
sempre maggiore. È uno dei metodi con cui oggi si insegna a un robot a
camminare, ad afferrare oggetti o a mantenere l'equilibrio. Quando questo
apprendimento usa {doc}`reti neurali a molti strati </Introduzione/overview>`,
si parla di *deep reinforcement learning*.

Consideriamo un robot che deve imparare a camminare. Gli elementi di questo
problema hanno nomi precisi, che si ritrovano nei due {doc}`capitoli sul
reinforcement learning </ReinforcementLearning/overview>`. Si chiama **agente**
chi decide, in questo caso il programma che comanda il robot, e **ambiente**
tutto ciò con cui l'agente interagisce: il pavimento, la gravità, la regola che
assegna le ricompense e anche il corpo del robot. Lo **stato** $s_t$ descrive
la situazione nell'istante $t$ in cui l'agente deve decidere: ad esempio, la
postura del corpo e la velocità con cui il robot sta cadendo.

A questo punto l'agente sceglie un’**azione** $a_t$, cioè una mossa, e
l'ambiente risponde con la ricompensa $r_{t+1}$, ricevuta subito dopo, e con il
nuovo stato $s_{t+1}$. La **policy** $\pi$ (la lettera greca, non $3{,}14$),
infine, è la regola con cui l'agente sceglie l'azione in ogni stato, anche
tirando a sorte, ed è ciò che il programma deve imparare: ad esempio, portare
avanti una gamba quando il corpo pende in avanti. La traduzione «politica» è
fuorviante: il senso è «strategia» o «regola di comportamento», e anche nei
testi italiani si scrive di solito *policy*.

La {numref}`fig-agente-ambiente` riunisce questi elementi. I pedici, cioè i
piccoli indici in basso a destra delle lettere, indicano soltanto l'istante:
$t+1$ è quello subito dopo $t$.

```{figure} ../figures/reinforcement-learning-agenti-stati-azioni.svg
:name: fig-agente-ambiente
:alt: "Anello fra due blocchi: l'agente invia un'azione all'ambiente; l'ambiente restituisce all'agente il nuovo stato e una ricompensa numerica, e il ciclo ricomincia. Nessun altro canale collega i due: tutto ciò che l'agente sa del mondo passa da stato e ricompensa."
:width: 88%

L'anello fra l'agente e l'ambiente: l'agente invia la sua azione, l'ambiente
risponde con il nuovo stato e con la ricompensa, e il ciclo ricomincia. Fra i
due non passa nient'altro.
```

`````{tab} Elementare
L'ingegnere non spiega al robot come piegare le ginocchia: stabilisce soltanto
la regola che assegna le ricompense, per esempio *un punto per ogni passo avanti*.
Nei primi tentativi il robot cade quasi subito, e ottiene $2$ punti, poi $3$,
poi di nuovo $2$.

Ogni tentativo lascia una traccia: il programma annota che cosa ha fatto fare
al robot e quanti punti ne ha ricavato. Quando li somma, conta il tempo
dall'inizio della prova: un punto ottenuto subito pesa più di uno ottenuto dopo
dieci secondi, e quelli molto lontani non pesano quasi niente.

Il motivo è che un robot che camminasse senza cadere mai accumulerebbe infiniti
punti, e fra due prove che valgono entrambe infinito non si può scegliere.
Supponiamo invece che il peso dei punti si dimezzi a ogni secondo. Un robot che
facesse un passo al secondo per sempre otterrebbe $1 + 0{,}5 + 0{,}25 + \dots$,
che non supera mai $2$. Uno che ne facesse due al secondo otterrebbe di più,
e le due prove si possono confrontare.

Il programma non sceglie le mosse a colpo sicuro: le estrae a sorte, come se
tirasse un dado. A ogni stato del robot (ad esempio «sbilanciato in avanti»,
«piegato su un ginocchio», «in equilibrio») corrisponde un dado diverso.
L'insieme di questi dadi è la policy. Sono però dadi particolari, perché il
risultato è la spinta da dare a un motore, e la spinta può assumere qualunque
valore fra il minimo e il massimo.

All'inizio il programma non sa quali mosse servano a camminare, e i dadi gli
servono per esplorare: prova a caso spinte diverse, più spesso piccole, e
scopre quali fanno guadagnare punti.

Dopo ogni serie di prove il programma ritocca i dadi di pochissimo, e
l'apprendimento sta tutto in questi ritocchi. Se una prova vale più punti del
solito, ad esempio $1{,}5$ invece di $1$, in ciascuno dei dadi tirati il programma
rende un po’ più probabile la mossa scelta; se ne vale di meno, la rende un po’
meno probabile. Dopo migliaia di ripetizioni i dadi favoriscono sempre di più
le mosse che servono a camminare, e i passi fatti prima di cadere diventano
$10$, poi $50$, poi $500$.

Resta il problema delle migliaia di cadute, che il robot vero non potrebbe
permettersi: si romperebbe alla decima. Per questo al suo posto cade una copia,
dentro una simulazione al computer, cioè in una specie di videogioco.

La simulazione, però, non coincide del tutto con la realtà: il pavimento vero è
un po’ più scivoloso di quello simulato, i motori veri rispondono con un
leggero ritardo, e la camminata che nella copia era perfetta può far inciampare
il robot vero. Trasferire al robot vero tutto ciò che la copia ha imparato
resta un problema aperto.
`````

`````{tab} Superiore
In termini formali la policy è una distribuzione di probabilità $\pi(a \mid s)$
sulle azioni: nello stato $s_t$ l'agente estrae da essa l'azione $a_t$.
L'obiettivo è trovare la policy che rende massima, in media, la somma scontata
delle ricompense, cioè il **ritorno atteso**
$\mathbb{E}_{\pi}\!\left[\sum_{t=0}^{\infty} \gamma^{\,t} r_{t+1}\right]$. La
media è presa sulle traiettorie che la policy $\pi$ genera, e $\gamma \in [0,
1)$ è il **fattore di sconto**, che attenua il peso delle ricompense future.

Se le ricompense sono limitate, $|r_t| \le r_{\max}$, lo sconto rende finita la
somma di infiniti termini: confrontandola con una serie geometrica si ottiene

$$
\left|\sum_{t \ge 0}\gamma^t r_{t+1}\right| \le \sum_{t \ge 0}\gamma^t r_{\max} = \frac{r_{\max}}{1-\gamma}.
$$

Con $\gamma = 1$, invece, la somma può divergere, e due policy con ritorno infinito
non si possono confrontare.

Nella robotica, con azioni continue (le coppie ai motori), si usano i metodi
detti *policy gradient*. La policy è una distribuzione $\pi_\theta(a \mid s)$,
tipicamente una gaussiana la cui media è l'uscita di una rete neurale con
parametri $\theta$, e a ogni aggiornamento $\theta$ si sposta nella direzione
che fa crescere il ritorno atteso $J(\theta) =
\mathbb{E}_{\pi_\theta}\big[\sum_t \gamma^{t} r_{t+1}\big]$, cioè lungo il suo
gradiente:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[\sum_{t}
\gamma^{\,t}\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t\right],
\qquad G_t = \sum_{k \ge t} \gamma^{\,k-t} r_{k+1},
$$

dove $G_t$ è il ritorno scontato dal passo $t$ in poi. Con questo aggiornamento
un ritorno positivo rende più probabile l'azione che lo precede, tanto più
quanto più è alto, e uno negativo la rende meno probabile: su questa regola si
basa l'algoritmo REINFORCE {cite}`williams1992simple`.

Nella formula non compare il modo in cui l'ambiente risponde alle azioni, che
non dipende da $\theta$ e che di solito l'agente non conosce: per stimare il
gradiente basta far agire il robot e registrare stati, azioni e ricompense. Lo
permette l'identità $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log
\pi_\theta$, da cui parte la
{doc}`derivazione </DeepReinforcementLearning/policy-gradient>`.

Il fattore $\gamma^{\,t}$ riduce il contributo dei passi lontani dall'inizio:
con $\gamma = 0{,}99$, il passo $500$ pesa meno di un centesimo del primo, e da
ciò che accade tardi non si imparerebbe quasi niente. Per questo nelle
implementazioni lo si omette, anche se la direzione seguita non è più
esattamente quella di $\nabla_\theta J$.

La stima del gradiente ha però varianza alta: cambia molto da un gruppo di
prove all'altro, quindi gli aggiornamenti successivi in parte si annullano e
l'apprendimento è lento e instabile. Per questo a $G_t$ si sottrae una
*baseline* $b(s_t)$ che non dipende dall'azione. Di solito la sottrazione
riduce molto la varianza, e non introduce errore sistematico, perché il
gradiente del logaritmo della policy ha media nulla: $\mathbb{E}_{a \sim
\pi_\theta}[\nabla_\theta \log \pi_\theta(a \mid s)] = \nabla_\theta \int
\pi_\theta(a \mid s)\,\mathrm{d}a = \nabla_\theta 1 = 0$.

L'addestramento avviene quasi sempre in simulazione, perché richiede migliaia
di prove, e di cadute, che romperebbero il robot fisico. Attriti e ritardi
simulati, però, non coincidono del tutto con quelli reali, e il passaggio al
robot fisico (*sim-to-real*) resta un problema aperto.
`````

In simulazione come sul robot vero, [la ricompensa è l'unico giudizio che
l'agente riceve sul proprio operato]{.pt-matita}. È soltanto un numero, e non
dice quale fosse l'azione giusta. Spesso, inoltre, arriva molte azioni dopo
quella che lo ha causato: il robot, ad esempio, cade adesso, e smette di
guadagnare punti, per un passo storto fatto tre secondi fa.

Resta quindi da stabilire a quale azione, fra le tante, vada attribuito il
merito, o la colpa, di un punteggio arrivato dopo. È il problema
dell’**assegnazione del credito** (*credit assignment*), una delle questioni
centrali del reinforcement learning: chi premia allo stesso modo tutte le mosse
di una prova riuscita premia anche quelle sbagliate.

Al di là dei robot, l'AI è entrata in campi molto diversi: il raffreddamento
dei data center (i centri di elaborazione dati), la lettura di un
elettrocardiogramma e un problema di biologia rimasto aperto per mezzo secolo.
La {doc}`Conclusione
</Introduzione/conclusione>` racconta questi tre esempi.
