---
titolo_ricerca: "La torta di LeCun: il dibattito sul reinforcement learning"
descrizione: "L'argomento di LeCun per cui il rinforzo è solo la ciliegina, che
  cosa propone al suo posto, le obiezioni di chi non è d'accordo e la lettura di
  Karpathy."
---
# La ciliegina: il dibattito sul rinforzo

Nella torta di LeCun l'apprendimento per rinforzo è la ciliegina. L'immagine è
efficace, e relega in un ruolo marginale una materia che occupa due capitoli
interi, {doc}`Reinforcement Learning </ReinforcementLearning/overview>` e
{doc}`Deep Reinforcement Learning </DeepReinforcementLearning/overview>`. La
critica va presa sul serio, sia perché a muoverla sono ricercatori del campo,
sia perché si fonda sull'argomento dei bit esposto nell’{doc}`apertura del
capitolo </AutoSupervisione/overview>`, cioè su quanto è grande la correzione
che il modello riceve.

Le posizioni che seguono appartengono a studiosi tuttora attivi e riguardano
una questione ancora aperta, per cui ciascuna va attribuita con precisione a
chi l'ha sostenuta. La cautela è necessaria perché due di queste tesi si
somigliano al punto da poter essere scambiate l'una per l'altra.

## L'argomento, in due mosse

Le critiche all'apprendimento per rinforzo «puro», cioè usato da solo per
costruire un sistema a partire da zero, sono quattro. Due riguardano il
segnale: la sua scarsità, perché porta pochissima informazione, e
l'assegnazione del credito, cioè la necessità di dividere quel poco fra tutte
le decisioni che lo hanno preceduto. Queste due critiche vanno lette come parti
dello stesso ragionamento, e non come obiezioni separate.

Le altre due sono trattate altrove. La prima riguarda la ricompensa scritta
male e poi ottimizzata alla lettera, di cui si occupano il {doc}`capitolo sul
deep reinforcement learning </DeepReinforcementLearning/overview>` e la
{doc}`sezione sul post-addestramento </Transformers/post-training>`. La seconda
riguarda la quantità di esperienza che serve a chi impara per tentativi nel
mondo, invece che dentro un modello del mondo, ed è la tesi del {doc}`capitolo
sui world model </WorldModels/overview>`.

`````{tab} Elementare

Torniamo alla giornata passata nel bosco a osservare gli uccelli, al termine
della quale qualcuno ti dice soltanto: «oggi hai fatto bene».

Conosci già la prima obiezione: quel giudizio dice pochissimo, perché è una
frase sola per una giornata intera. Se qualcuno avesse commentato i tuoi
avvistamenti uno per uno, avresti ricevuto migliaia di volte più informazione.

La seconda obiezione è più insidiosa e non riguarda la quantità: per
esserti utile, quella frase va distribuita fra tutte le cose che hai fatto, e
in una giornata ne hai fatte centinaia. Hai preso il sentiero giusto, ti sei
fermato troppo presto in una radura, hai aspettato con pazienza per mezz'ora
sotto un faggio e, a un certo punto, hai fatto rumore e messo in fuga tutti
gli uccelli.

La sera il giudizio è positivo. Ne ricavi che la giornata è andata bene ma,
poiché non sai distinguere le azioni buone da quelle cattive, tendi a ripetere
tutto, compresi la sosta inutile e il rumore.

In parte si può rimediare. Confronta la giornata con quelle che passi di
solito: se ricevi lo stesso «bene» di sempre, la giornata non è andata meglio
del solito, e non c'è ragione di ripetere tutto ciò che hai fatto. Fatti
accompagnare da qualcuno che, dopo molte uscite, provi a dirti come sta
andando mentre stai ancora camminando. Dai più peso alle azioni compiute poco
prima di un avvistamento riuscito che a quelle di sei ore prima, perché a
quella distanza colpa e merito si perdono comunque. Sono rimedi veri e aiutano
a distribuire il giudizio, ma nemmeno chi ti accompagna ha sentito altro che
la frase della sera: nessuno di questi rimedi crea un'informazione che non hai
ricevuto.

[Le due obiezioni si moltiplicano invece di sommarsi]{.pt-matita}. Poca
informazione sarebbe già un problema da sola; se poi quel poco va distribuito
fra centinaia di decisioni che non sai distinguere, il problema diventa di un
altro ordine. E più lunga è la giornata, più sono le decisioni fra cui
dividerlo. Ripetere la stessa giornata dieci volte, ricevendo ogni sera la sua
frase, non cambia la sostanza: ogni giornata riceve ancora una frase sola, da
dividere fra tutte le tue azioni.

`````

`````{tab} Superiore

Il primo argomento è quantitativo e riguarda il tetto di informazione, cioè il
numero massimo di bit che il bersaglio può portare. Con una ricompensa
binaria, come quella verificabile dei problemi di matematica, il bersaglio del
rinforzo porta al più un bit per episodio. Nel pre-addestramento
auto-supervisionato, invece, il tetto è dell'ordine di $10^5$ bit per esempio,
e il rapporto fra i due tetti è quello che stampa il programma
dell’{doc}`apertura del capitolo </AutoSupervisione/overview>`. Anche tenendo
conto dell'entropia reale del testo, cioè fra $2 \cdot 10^4$ e $4 \cdot 10^4$
bit, la differenza resta di quattro ordini di grandezza.

Campionare più risposte allo stesso problema, come fanno i metodi a gruppi
della {doc}`sezione sul post-addestramento </Transformers/post-training>`,
moltiplica i bit per problema al più per il numero delle risposte. La
conclusione però non cambia, perché ciascuna risposta riceve ancora un voto
solo.

Il secondo argomento è strutturale e riguarda l’**assegnazione del credito**
(*credit assignment*). Il ritorno $R$ osservato alla fine di una traiettoria
$\tau = (s_0, a_0, \dots, s_{T-1}, a_{T-1})$ non dice quale delle $T$ azioni
abbia contribuito al risultato. Consideriamo la forma più semplice del
gradiente di policy, con la ricompensa assegnata soltanto alla fine
dell'episodio e senza sconto, che è il caso della ricompensa verificabile. Il
ritorno accumulato dal passo $t$ in poi è allora lo stesso numero $R$ per ogni
$t$, e la stima del gradiente diventa

$$
\nabla_\theta J(\theta) \;\approx\;
\frac{1}{M}\sum_{m=1}^{M} R^{(m)} \sum_{t=0}^{T-1}
\nabla_\theta \log \pi_\theta\!\left(a^{(m)}_t \mid s^{(m)}_t\right),
$$

dove $M$ è il numero di traiettorie campionate e $J(\theta)$ è il ritorno
atteso della policy. Per ogni traiettoria c'è un solo scalare $R^{(m)}$, che
moltiplica il gradiente di tutte le azioni di quella traiettoria. Ne segue che,
in un episodio riuscito, le azioni buone e quelle cattive ricevono lo stesso
coefficiente, e la probabilità di ciascuna viene spinta verso l'alto.

Con ricompense assegnate passo per passo, i ritorni dal passo $t$ in poi
differirebbero da un passo all'altro, ma resterebbero comunque somme di tutte
le ricompense successive. La sezione su {doc}`REINFORCE e actor-critic
</DeepReinforcementLearning/policy-gradient>` mostra come attenuare il
problema: una linea di base riduce la varianza, un critico stima il vantaggio
azione per azione, e lo sconto accorcia l'orizzonte di attribuzione. Sono
attenuazioni reali, ma nessuna di esse crea un'informazione che nel segnale non
c'era.

I due argomenti si compongono: [i bit sono pochi, e vanno per giunta
distribuiti su un numero di decisioni che cresce con la lunghezza
dell'episodio]{.pt-matita}.

`````

La {numref}`fig-credito-spalmato` mostra l'assegnazione del credito mentre
avviene. Ferma, la scena sarebbe soltanto una fila di riquadri riempiti tutti
allo stesso modo; in movimento si vede da dove viene quell'uguaglianza, che è
proprio il problema.

```{figure} ../figures/credito-spalmato.svg
:name: fig-credito-spalmato
:alt: Una fila di dodici riquadri, i passi di una traiettoria; cinque sono bordati di terracotta perché in quei passi l'agente ha sbagliato. Una testa percorre la fila da sinistra a destra un passo alla volta; alla fine compare un solo riquadro con il ritorno, più uno. Da lì partono dodici archi che tornano indietro fino a ogni riquadro e li riempiono tutti dello stesso colore. Sotto, due righe di numeri: la riga del peso porta più uno dodici volte identiche, la riga del merito cambia fra più uno e meno uno da un passo all'altro.
:width: 100%

Alla fine arriva un solo numero, che torna indietro su tutti i passi. La riga
del **peso** è quella che l'algoritmo applica a ciascun passo, e ha lo stesso
valore dappertutto; la riga del **merito** è quella che l'algoritmo non vede, e
cambia da un passo all'altro fra più uno e meno uno. I passi bordati di
terracotta, quelli in cui l'agente ha sbagliato, ricevono la stessa spinta di
tutti gli altri.
```

## Che cosa propone LeCun al suo posto

Per LeCun la conseguenza di questo argomento [non è che il rinforzo sia
inutile, ma che sia usato nel posto sbagliato]{.pt-matita}. Il rinforzo va bene
per rifinire una policy, cioè la regola con cui un agente sceglie che cosa
fare, quando la comprensione del mondo è già stata costruita in altro modo; non
va bene, invece, per costruire quella comprensione.

Nel capitolo sui modelli a energia, la sezione {doc}`Paesaggi di oggi
</ModelliEnergia/paesaggi-di-oggi>` riporta l'elenco delle quattro rinunce che
LeCun ripete nelle sue conferenze. La quarta
chiede di abbandonare l'apprendimento per rinforzo in favore del **controllo
predittivo basato su modello** (*model predictive control*): il sistema
costruisce un modello di come funziona il mondo, pianifica dentro quel modello
e ricorre ai tentativi soltanto per correggerlo quando la previsione sbaglia.

L'argomento dei bit esposto nell'apertura spiega questa rinuncia. Se ogni
interazione con il mondo reale restituisce pochi bit, un sistema che impara
*soltanto* interagendo ha bisogno di un numero di interazioni che nessun corpo
fisico potrebbe compiere. Se invece la comprensione del mondo si costruisce
osservando, cioè con un segnale grande quanto il dato, l'interazione serve solo
dove la previsione fallisce, e ne basta pochissima. Lo stesso calcolo
diventa così un criterio per progettare una macchina.

Questa proposta è una posizione dentro un dibattito aperto, e non un risultato:
dice come andrebbe costruita una macchina, e le macchine costruite in questo
modo non sono ancora quelle che funzionano meglio. La {doc}`via di LeCun
</WorldModels/jepa>`, nel capitolo sui world model, la esamina così:
come una proposta da prendere sul serio, non come un risultato.

## Come lo dice Karpathy

Andrej Karpathy, fra i fondatori di OpenAI e dal 2017 al 2022 responsabile
dell'intelligenza artificiale in Tesla, ha formulato l'argomento in modo
particolarmente netto in un'intervista del 17 ottobre 2025
{cite}`karpathy2025dwarkesh`. Descrive che cosa succede quando si addestra un
modello a risolvere un problema di matematica: il modello genera centinaia di
tentativi, e si tengono quelli che arrivano alla risposta giusta. Ogni
tentativo è una traiettoria, cioè la sequenza dei passi con cui il modello
arriva a una risposta, e aumentarne il peso rende più probabili, la volta
successiva, tutte le scelte che la compongono:

> Mi piace dirlo così: stai aspirando la supervisione attraverso una
> cannuccia. Hai fatto tutto questo lavoro, che poteva essere un minuto di
> svolgimento, e stai aspirando i bit di supervisione del segnale di ricompensa
> finale attraverso una cannuccia, e li stai diffondendo a tutta la
> traiettoria, e usi quello per alzare o abbassare il peso di quella
> traiettoria.[^straw]

Sull'assegnazione del credito è ancora più netto:

> Dà quasi per scontato che ogni singolo pezzetto della soluzione che hai
> prodotto e che è arrivata alla risposta giusta fosse la cosa corretta da
> fare, il che non è vero. Puoi essere finito in vicoli ciechi prima di
> arrivare alla soluzione giusta. Ognuna di quelle cose sbagliate che hai
> fatto, purché tu sia arrivato alla soluzione corretta, verrà rinforzata come
> «fanne ancora». È terribile. È rumore.[^rumore]

[^straw]: «The way I like to put it is you're sucking supervision through a
straw. You've done all this work that could be a minute of rollout, and you're
sucking the bits of supervision of the final reward signal through a straw and
you're broadcasting that across the entire trajectory and using that to upweight
or downweight that trajectory» {cite}`karpathy2025dwarkesh`. La traduzione
in italiano è nostra, come quelle che seguono.

[^rumore]: «It almost assumes that every single little piece of the solution
that you made that arrived at the right answer was the correct thing to do,
which is not true. You may have gone down the wrong alleys until you arrived at
the right solution. Every single one of those incorrect things you did, as long
as you got to the correct solution, will be upweighted as, "Do more of this."
It's terrible. It's noise» {cite}`karpathy2025dwarkesh`.

Nella stessa risposta, però, Karpathy dice anche altro, e chi tralascia questa
parte gli attribuisce una posizione che non è la sua:

> L'apprendimento per rinforzo è terribile. Solo che tutto quello che avevamo
> prima è molto peggio, perché prima ci limitavamo a imitare le persone.

Poche righe dopo osserva che il rinforzo permette di fare meglio della sola
imitazione, che su certi problemi si può migliorare senza traiettorie di
esperti da copiare, e che «il modello può anche scoprire soluzioni che una
persona potrebbe non trovare mai. È incredibile. Eppure, è ancora stupido».

[La sua non è dunque una richiesta di abbandonare il rinforzo]{.pt-matita}, ma
la tesi che lo strumento usato oggi sia molto peggiore di quanto si creda, e
che il campo abbia bisogno di qualcosa in più.

## Un'attribuzione da rimettere a posto

Accanto alla critica di Karpathy ce n'è un'altra, abbastanza vicina da poter
essere scambiata con la sua. Tenerle distinte serve, perché è facile
attribuire una posizione a chi non l'ha espressa, soltanto perché il racconto
suona plausibile.

Secondo questa seconda tesi, l'apprendimento per rinforzo applicato ai modelli
linguistici non aggiungerebbe capacità nuove: si limiterebbe a restringere e
selezionare percorsi di ragionamento che il modello aveva già acquisito nel
pre-addestramento.

È una tesi tecnica precisa, formulata da Yang Yue e colleghi in un lavoro
dell'aprile 2025 {cite}`yue2025rlvr`. Nasce da una misura e non da
un'opinione, e la parte più interessante del lavoro è il modo in cui la misura
è costruita.

`````{tab} Elementare

Come si misura se un addestramento ha aggiunto capacità nuove o ha soltanto
messo ordine in quelle che c'erano già? Gli autori usano un'idea semplice:
invece di chiedere al modello una sola risposta, gliene chiedono molte per la
stessa domanda, e controllano se almeno una è giusta.

Se chiedi una sola risposta, vince il modello addestrato con il rinforzo, che
è più affidabile e indovina più spesso al primo tentativo. Se ne chiedi
moltissime, invece, succede il contrario: è il modello di partenza, quello che
il rinforzo non ha mai modificato, a risolvere problemi che l'altro non
risolve. Nelle misure degli autori il sorpasso avviene già dopo qualche decina
o qualche centinaio di tentativi, e non a numeri irraggiungibili.

Secondo gli autori, l'addestramento non ha quasi mai insegnato qualcosa di
nuovo: ha reso più probabili alcune strade che il modello sapeva già percorrere
e, così facendo, ha reso improbabili le altre. Il modello è diventato più
preciso, ma le strade che percorre si sono ridotte.

La conclusione non va portata oltre ciò che la misura dice, e sono gli autori i
primi ad avvertirlo. Il metodo delle molte risposte non si può spingere
all'infinito: con un numero smisurato di tentativi, prima o poi la risposta
giusta comparirebbe anche premendo i tasti a caso, e il confronto non direbbe
più niente.

La misura, inoltre, riguarda il modo in cui questo addestramento si faceva
nella primavera del 2025, e non un limite di principio. Un lavoro uscito poche
settimane dopo, allungando di molto l'addestramento e variando i problemi, ha
ottenuto un modello che risolve problemi su cui il modello di partenza fallisce
sempre, per quanti tentativi gli si concedano.

`````

`````{tab} Superiore

Il protocollo di misura è il **pass@$k$**, cioè la probabilità che almeno una
fra $k$ risposte campionate indipendentemente per la stessa domanda sia
corretta. Al crescere del numero di risposte diventa una misura del confine
delle capacità, e non della loro affidabilità: per $k = 1$ premia il modello
che risponde correttamente al primo tentativo, per $k$ grande premia quello che
*possiede* la soluzione da qualche parte nella propria distribuzione, anche se
la produce di rado. Una stima fatta con soli $k$ tentativi sarebbe molto
variabile. Si campionano invece, per ogni problema, $n \ge k$ risposte, di cui
$c$ corrette, e si usa lo stimatore non distorto introdotto per la generazione
di codice {cite}`chen2021evaluating`,

$$
\widehat{\text{pass@}k} \;=\; 1 - \binom{n-c}{k} \Big/ \binom{n}{k},
$$

che si media poi sui problemi. Nel lavoro di Yue e colleghi $n$ coincide con il
$k$ più grande delle curve, cioè 128, 256 o 1024.

Indichiamo con **RLVR** il rinforzo con ricompensa verificabile
(*reinforcement learning with verifiable rewards*), cioè con una ricompensa che
un controllo automatico assegna senza il giudizio di nessuno. Nelle parole
della versione finale dell'articolo, il risultato è che «l'addestramento
attuale suscita di rado schemi di ragionamento fondamentalmente nuovi. Mentre i
modelli addestrati con RLVR superano i loro modelli base per valori più piccoli
di $k$ (per esempio $k=1$), i modelli base ottengono un punteggio pass@$k$ più
alto quando $k$ è grande» {cite}`yue2025rlvr`. La prima versione, dell'aprile
2025, era più netta sul primo punto («non» suscita) e più cauta sul secondo
(punteggio «paragonabile o perfino più alto»).

Gli autori osservano inoltre che il confine delle capacità di ragionamento
spesso si restringe man mano che l'addestramento procede. Gli esperimenti sui
problemi di matematica usano come modelli base Qwen2.5 da 7, 14 e 32 miliardi
di parametri e LLaMA-3.1-8B, confrontati con le rispettive versioni addestrate
con GRPO. Un confronto separato riesegue nelle stesse condizioni sei algoritmi
diffusi di RLVR, e trova che si comportano in modo simile. Il campionamento usa
una temperatura di $0{,}6$, un top-$p$ di $0{,}95$ e al più $16\,384$ token per
risposta.

Le curve pubblicate arrivano al più a $k = 1024$, ma il sorpasso avviene prima
di quel valore, «man mano che $k$ cresce fino a decine o centinaia». Sul banco
di prova Minerva, ad esempio, con il modello da 32 miliardi di parametri, a
$k = 128$ il modello base risolve circa il 9% di problemi in più di quello
addestrato.

Il lavoro stesso pone tre avvertenze. La prima è che la misura riguarda gli
schemi di ragionamento accessibili per campionamento: la conclusione verte
sulla distribuzione del modello base, e non su un'impossibilità di
principio. La seconda è che il pass@$k$ non si può estrapolare all'infinito,
perché, come scrivono gli autori, «con un $k$ astronomicamente grande perfino
il campionamento uniforme sul dizionario dei token inciamperebbe nel percorso
di ragionamento corretto». La terza è che il titolo dell'articolo è una
domanda, e la risposta che il lavoro dà vale per l'impostazione di
addestramento corrente, con gli algoritmi e i benchmark esaminati. Trarne la
conclusione che «il rinforzo non serve» è un salto che il lavoro non
autorizza.

L'impostazione corrente, però, appartiene a un momento preciso. Sei settimane
dopo la prima versione, ProRL {cite}`liu2025prorl` risponde esplicitamente a
Yue e colleghi, e attribuisce il loro risultato a due limiti di metodo: i
problemi erano quasi solo di matematica, un ambito in cui i modelli sono spesso
già addestrati fin troppo, e gli addestramenti duravano poche centinaia di
passi.

ProRL ne esegue più di duemila, tiene sotto controllo la divergenza da una
policy di riferimento che viene aggiornata di tanto in tanto, ed estende i
compiti al codice, ai problemi scientifici, ai rompicapi logici e alle
istruzioni da seguire. Ne ottiene un modello da un miliardo e mezzo di
parametri che supera il modello di partenza su un ampio intervallo di $k$,
anche su problemi in cui il modello di partenza fallisce «qualunque sia il
numero di tentativi». Gli autori riconoscono però che su alcune prove di
matematica il loro modello ha un confine uguale o più stretto di quello di
partenza, come avevano osservato Yue e colleghi.

Le due misure non si contraddicono sui fatti: insieme dicono che la
risposta dipende da quanto a lungo, e su che cosa, si addestra il modello, e
la domanda resta aperta.

`````

[Le due posizioni sono compatibili, ma vanno tenute distinte]{.pt-matita}.
Karpathy sostiene che il segnale è povero e mal distribuito; Yue e colleghi
misurano che, con l'impostazione della primavera del 2025, il confine delle
capacità non si allarga. La seconda tesi non è di Karpathy, e chi fonde le due
gli attribuisce una misura che non ha fatto e una conclusione che lui
contraddice nella stessa intervista, quando afferma che il rinforzo fa scoprire
soluzioni che una persona potrebbe non trovare.

## E chi non è d'accordo

Fermarsi alle critiche, però, darebbe un'impressione falsa: mentre si discuteva
di ciliegine, l'apprendimento per rinforzo ha ottenuto due risultati
importanti.

Il primo è che gli assistenti conversazionali di uso comune sono rifiniti
con il rinforzo. La {doc}`sezione sul post-addestramento
</Transformers/post-training>` riporta il confronto: un modello piccolo, ma
rifinito sulle preferenze umane, nel giudizio delle persone batteva un modello
più di cento volte più grande. Se il rinforzo è una ciliegina, è una ciliegina
che ha cambiato il sapore della torta. Oggi, peraltro, una parte di
quell'effetto si ottiene anche senza rinforzo, con l'ottimizzazione diretta
delle preferenze descritta nella stessa sezione.

Il secondo è più recente e tocca più da vicino la questione. I modelli
cosiddetti «ragionanti» si addestrano con il rinforzo su problemi la cui
risposta si può verificare, controllando che un risultato matematico sia
corretto o che un programma superi una batteria di test: la ricompensa, così,
non richiede il giudizio di nessuno. In questi problemi il metodo non solo
funziona, ma fa emergere comportamenti che nessuno aveva programmato, come
rileggere i propri passaggi e cambiare strada.

Questi comportamenti sono descritti nel lavoro su DeepSeek-R1, uscito come
rapporto tecnico nel gennaio 2025 e in forma estesa su *Nature* nel settembre
dello stesso anno {cite}`guo2025deepseek`. Compaiono nella variante addestrata
con il solo rinforzo a partire dal modello base. La questione posta da Yue e
colleghi è questa: se nascano dal rinforzo o fossero già in germe nel
modello base.

L'osservazione su DeepSeek-R1 convive senza contraddizione con il loro
risultato, e le due cose insieme portano a una conclusione:
l'addestramento sposta massa di probabilità verso le strade premiate, e questo
è utilissimo, ma non equivale a insegnare una strada nuova.

Le due critiche, la scarsità del segnale e l'assegnazione del credito,
riguardano il rinforzo come unico maestro, cioè l'idea di costruire un sistema
per tentativi ed errori a partire da zero. Né LeCun né Karpathy propongono di
farlo: la ciliegina è una ciliegina perché viene dopo, su una torta già cotta.
[Criticare il rinforzo come unico maestro non equivale quindi a criticarlo come
rifinitura]{.pt-matita}, eppure le due affermazioni si somigliano tanto da
essere scambiate di continuo.

## Cambiare la quantità, invece di arricchire il premio

Tutte queste critiche hanno la stessa forma: il segnale è povero. La risposta
più ovvia è arricchirlo, ed è quello che di fatto si fa, con un critico che
assegna un voto passo per passo, con un premio interno per la novità o con un
giudice che commenta le soluzioni parziali. Esiste però una risposta di tipo
diverso, che invece di arricchire il premio cambia la quantità da ottimizzare.
È l'unica obiezione di principio, mentre le altre risposte sono rimedi.

Questa risposta viene dall'esterno dell'informatica. Nelle neuroscienze teoriche
esiste un quadro, l’inferenza attiva, che descrive percezione, pianificazione e
azione come un unico problema di inferenza {cite}`parr2022active`. Al posto
della ricompensa mette una grandezza da minimizzare, l’**energia libera
attesa** (*expected free energy*). Per un piano d'azione, l'energia libera
attesa misura quanto le osservazioni a cui il piano porterebbe si
discosterebbero da quelle preferite, e quanto lascerebbero incerti sullo stato
del mondo. È la versione rivolta al futuro dell'energia libera variazionale,
che l’{doc}`apertura del capitolo </AutoSupervisione/overview>` ha presentato
come tetto alla sorpresa delle osservazioni già arrivate. Qui interessa la sua
struttura, perché si scompone in due termini.

`````{tab} Elementare

Un uomo vuole un caffè, e l'esempio viene dagli studiosi dell'inferenza
attiva. In città ci sono due buoni bar: uno è aperto dal lunedì
al venerdì, l'altro soltanto nel fine settimana. Lui però non sa che giorno è.

Che cosa fa per prima cosa? Non va a un bar, ma guarda il calendario. Guardare
il calendario non gli procura nessun caffè, e non lo avvicina neppure a un
bar: gli dà soltanto *informazione*. Solo dopo, quando sa che giorno è, va al
bar giusto, ed è questa seconda azione a dargli ciò che voleva.

Le due azioni hanno valore per ragioni diverse: la prima risolve
un'incertezza, la seconda soddisfa una preferenza. Un sistema capace di
valutare soltanto la seconda non ha motivo di scegliere il calendario, perché
il calendario non dà caffè. Può solo scegliere a caso uno dei due bar e, come
osservano quegli stessi studiosi, spesso resta senza caffè.

Il rinforzo classico si trova nella stessa situazione. La ricompensa dice quanto
ti è andata bene, e non quanto hai imparato; per questo, quando l'esplorazione
serve, bisogna incoraggiarla a parte, con un premio aggiunto apposta.
Nell'inferenza attiva, invece, il valore del sapere entra già nella quantità
che l'agente ottimizza, accanto al valore dell'ottenere, e i due si misurano
nella stessa unità. Così nessuno deve stabilire a parte quanto valga
un'occhiata al calendario rispetto a un sorso di caffè.

Resta però da stabilire quanto guardare e quanto prendere. Se in città aprisse
un terzo bar, mai provato, entrarci gli darebbe informazione e forse nessun
caffè: ci va o no? Dipende da quanto è forte la sua voglia. Chi ha una voglia
disperata di caffè va dritto al bar che conosce, mentre chi è tranquillo può
concedersi la scoperta; e a stabilire quanto sia forte la voglia è chi
costruisce l'agente.

Se infine al nostro uomo si toglie del tutto la voglia di caffè, gli resta
soltanto il calendario: lo guarda per il gusto di sapere che giorno è, e per
nient'altro. Si ottiene così, come caso particolare, il premio per la
curiosità che il rinforzo aggiunge a parte.

`````

`````{tab} Superiore

L’energia libera attesa di una politica $\pi$, cioè di un piano d'azione, si
scompone in

$$
G(\pi) \;=\; -\,\underbrace{I(\pi)}_{\text{valore epistemico}}
\;-\;\underbrace{\mathbb{E}_{Q(\tilde{o}\mid\pi)}\big[\ln P(\tilde{o} \mid C)\big]}_{\text{valore pragmatico}},
$$

dove $\tilde{o}$ e $\tilde{s}$ sono le osservazioni e gli stati futuri quando
si segue $\pi$,

$$
I(\pi) \;=\; \mathbb{E}_{Q(\tilde{o}\mid\pi)}\Big[
D_{\mathrm{KL}}\big[\,Q(\tilde{s}\mid\tilde{o},\pi)\,\big\|\,Q(\tilde{s}\mid\pi)\,\big]
\Big]
$$

è il **guadagno di informazione** atteso (*expected information gain*), cioè
di quanto quelle osservazioni ridurrebbero l'incertezza sugli stati. Il
simbolo $C$, infine, codifica le preferenze dell'agente, cioè le osservazioni
che l'agente si aspetta di incontrare.

La lettera $C$ è quella con cui la letteratura dell'inferenza attiva indica le
preferenze, e non va confusa con il compressore $C$ di «Capire è accorciare».
Minimizzare $G$ significa massimizzare la somma dei due termini.

Per la previsione congiunta di stati e osservazioni, la scomposizione usa la
forma $Q(\tilde{o}, \tilde{s} \mid \pi) = Q(\tilde{s} \mid \pi)\, P(\tilde{o}
\mid \tilde{s})$, che è quella adottata dagli autori. Con la stessa forma $G$
si può riscrivere anche come somma di rischio e ambiguità, come mostra {doc}`la
sezione sull'inferenza attiva </WorldModels/inferenza-attiva>`.

Gli autori ne traggono una conseguenza diretta: non occorre bilanciare
esplorazione e sfruttamento con un coefficiente scelto a mano. Poiché
«l'utilità e il valore dell'informazione emergono come due componenti
dell'energia libera attesa», entrambe le componenti «sono al servizio
dell'ottimizzazione della stessa funzione» {cite}`parr2022active`: i due valori
si misurano nella stessa unità, il nat.

Il bilanciamento, però, non scompare: gli stessi autori scrivono che è il peso
relativo dei due termini a decidere se il comportamento sia prevalentemente
esplorativo o di sfruttamento. Questo peso dipende da quanto sono nette le
preferenze. Se le si scrive come $P(\tilde{o} \mid C) \propto e^{\beta\,
u(\tilde{o})}$, dove $u$ è un'utilità e $\beta > 0$ è la precisione delle
preferenze, la differenza di valore pragmatico fra due politiche risulta
proporzionale a $\beta$. Ne segue che preferenze più nette spingono a
sfruttare, e a scegliere $\beta$ è chi costruisce il modello.

Il quadro ha inoltre una proprietà che aiuta a collocarlo: togliendo termini a
$G$ si ritrovano schemi già noti. Se si eliminano le preferenze, cioè si
annulla il valore pragmatico, il termine che resta, cambiato di segno, «è
variamente noto come sorpresa bayesiana attesa o motivazione intrinseca». È la
curiosità che la {doc}`sezione sull'esplorazione
</DeepReinforcementLearning/esplorazione-e-ricompensa>` costruisce come bonus
aggiunto alla ricompensa. Le due letture, dunque, non sono in concorrenza: una
è il caso particolare dell'altra.

`````

Restano due avvertenze, perché su questo punto sarebbe facile promettere
troppo. La prima è che i sistemi attuali, dagli assistenti conversazionali ai
modelli «ragionanti», non si addestrano in questo modo: l'inferenza attiva
nasce come teoria del comportamento biologico, e le sue realizzazioni sono
modelli di laboratorio, non sistemi in uso. La seconda viene dagli autori
stessi, e impedisce di presentarli come avversari di qualcuno: in apertura
scrivono che il quadro «non mira a rimpiazzare altri quadri di riferimento,
come la psicologia comportamentale, la teoria delle decisioni e
l'apprendimento per rinforzo», ma a comprenderli.

L'inferenza attiva mostra un punto preciso: [la povertà del segnale non è una
conseguenza inevitabile dell'imparare agendo, ma dipende da *quale* quantità
si è scelto di ottimizzare]{.pt-matita}. Il vero oggetto del contendere, più
che l'utilità del rinforzo, è se basti a spiegare da dove venga la
comprensione, ed è la domanda con cui si apre il {doc}`capitolo sui world
model </WorldModels/overview>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Nella torta di LeCun l'apprendimento per rinforzo è la ciliegina, e la
  ragione sta nei bit: il segnale che porta contiene pochissima informazione,
  una sola frase per un'intera giornata.
- A questa obiezione se ne aggiunge una seconda, più grave perché moltiplica la
  prima: quella frase va distribuita fra le centinaia di cose fatte durante la
  giornata, e nessuno dice quali fossero quelle buone. Se la giornata è andata
  bene, si tende a ripetere tutto, compresi gli sbagli.
- Karpathy lo dice con un'immagine: si aspira la supervisione attraverso una
  cannuccia, e poi si distribuisce quel poco su tutto ciò che si è fatto. Nella
  stessa risposta, però, dice anche che il rinforzo, per quanto terribile, è
  migliore di ciò che c'era prima, e che fa scoprire soluzioni che una persona
  potrebbe non trovare mai.
- La tesi secondo cui il rinforzo restringe le capacità del modello, invece di
  allargarle, non va confusa con quella di Karpathy: non è sua, ma di Yue e
  colleghi, che l'hanno misurata chiedendo al modello molte risposte alla
  stessa domanda invece di una sola. Con una sola risposta vince il modello
  addestrato, con moltissime vince quello di partenza. Il risultato vale per il
  modo in cui questo addestramento si faceva nella primavera del 2025: un
  lavoro di poche settimane dopo, con addestramenti molto più lunghi, ha
  ottenuto un modello che risolve problemi su cui quello di partenza fallisce
  sempre. Con un numero smisurato di tentativi, inoltre, il
  confronto non direbbe più niente, perché la risposta giusta comparirebbe
  anche premendo i tasti a caso.
- Anche l'altra parte ha argomenti forti: gli assistenti che si usano tutti i
  giorni sono rifiniti proprio con il rinforzo, e i modelli «ragionanti» si
  addestrano con il rinforzo sui problemi in cui la risposta si può
  verificare. Nessuno propone di abbandonare il rinforzo: si discute se basti a
  spiegare da dove venga la comprensione.
- LeCun non dice che il rinforzo sia inutile, ma che è usato nel posto
  sbagliato: serve a rifinire, non a costruire la comprensione, che si forma
  osservando. È una posizione dentro un dibattito aperto, e le macchine
  progettate in questo modo non sono ancora quelle che funzionano meglio.
- C'è poi una risposta di tipo diverso, che invece di arricchire il premio
  cambia la quantità da ottimizzare. Chi vuole un caffè e non sa che giorno è
  guarda prima il calendario, un gesto che non gli dà caffè ma informazione.
  Se il valore del sapere entra già nella quantità che l'agente ottimizza,
  l'esplorazione non va incoraggiata a parte con un premio; resta però da
  decidere quanto esplorare, e a deciderlo è la forza della voglia che chi
  costruisce l'agente gli assegna. Non è così che si addestrano i sistemi di
  oggi.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Le critiche al rinforzo «puro» sono quattro. Due sono trattate altrove (la
  ricompensa scritta male e ottimizzata alla lettera, e la quantità di
  esperienza che serve a chi impara per tentativi nel mondo); le due discusse
  qui sono aspetti dello stesso argomento.
- Quantità di informazione: il bersaglio è uno scalare per episodio, che con
  una ricompensa binaria porta al più un bit, contro un tetto dell'ordine di
  $10^5$ bit per esempio nel pre-addestramento auto-supervisionato (fra
  $2 \cdot 10^4$ e $4 \cdot 10^4$ con l'entropia reale del testo). La
  differenza è in ogni caso di quattro ordini di grandezza.
- Assegnazione del credito: nella forma più semplice del gradiente di policy,
  con ricompensa solo terminale e senza sconto, lo stesso ritorno $R^{(m)}$
  moltiplica $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ per ogni $t$ della
  traiettoria. La linea di base riduce la varianza, il critico stima il
  vantaggio azione per azione e lo sconto accorcia l'orizzonte di
  attribuzione, ma nessuno dei tre crea informazione che nel segnale non c'è.
- Karpathy {cite}`karpathy2025dwarkesh` parla di «sucking supervision through
  a straw», con i bit del ritorno finale diffusi «a tutta la traiettoria».
  Nella stessa risposta afferma però che tutto ciò che c'era prima del
  rinforzo è molto peggio, e che il modello «può anche scoprire soluzioni che
  una persona potrebbe non trovare mai».
- Un'attribuzione da non sbagliare: la tesi che l'RLVR restringa il confine
  delle capacità è di Yue e colleghi {cite}`yue2025rlvr`, che la misurano con
  il pass@$k$ (stimato con $1 - \binom{n-c}{k}/\binom{n}{k}$ su $n \ge k$
  campioni). I modelli addestrati vincono per $k$ piccolo, i modelli base per
  $k$ grande. Il risultato vale per gli addestramenti dell'aprile 2025, e non
  in linea di principio: ProRL {cite}`liu2025prorl`, con più di duemila passi,
  il controllo della divergenza dalla policy di riferimento e compiti vari,
  ottiene un modello che supera il modello base anche dove questo fallisce per
  ogni $k$.
- Gli argomenti a favore: il post-addestramento sulle preferenze e l'RLVR sui
  domini verificabili funzionano, e non contraddicono il risultato di Yue e
  colleghi. Spostare massa di probabilità verso le strade premiate è utile, ma
  non equivale a insegnare una strada nuova.
- La proposta di LeCun: nel costruire la comprensione il rinforzo va
  sostituito dal controllo predittivo basato su modello, e resta come
  strumento di rifinitura. È una posizione dentro un dibattito aperto, non un
  risultato.
- Inferenza attiva {cite}`parr2022active`: l'energia libera attesa $G(\pi)$ si
  scompone in valore epistemico e valore pragmatico (con la previsione
  fattorizzata $Q(\tilde{o},\tilde{s}\mid\pi) =
  Q(\tilde{s}\mid\pi)\,P(\tilde{o}\mid\tilde{s})$), quindi i due valori si
  misurano nella stessa unità e non serve un coefficiente di conversione. Il
  bilanciamento però resta, e dipende dal peso relativo dei due termini, cioè
  da quanto sono nette le preferenze. Tolte le preferenze resta, cambiata di
  segno, la motivazione intrinseca, e il bonus di curiosità si ritrova così
  come caso particolare. È un quadro di laboratorio, non il modo in cui si
  addestrano i sistemi di oggi.
```

`````

Dal dibattito si ricava un criterio: per giudicare un metodo di addestramento
si guarda anzitutto quanta informazione porta il segnale su cui si basa, e poi
fra quante scelte quel poco va diviso. Nel {doc}`capitolo sui world model
</WorldModels/overview>` il segnale resta la previsione, ma ne cambia
l'oggetto. Invece di ricostruire i pixel della parte coperta di un dato, se ne
prevede la rappresentazione e, per un sistema che deve agire, si prevede come
cambia il mondo dopo un'azione.
