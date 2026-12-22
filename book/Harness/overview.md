---
titolo_ricerca: "Harness engineering: tutto ciò che circonda il modello"
descrizione: "Che cos'è l'harness di un agente: il ciclo, i file, gli strumenti
  e i controlli attorno al modello, e che cosa manca quando l'agente sbaglia."
---
# Harness engineering: tutto ciò che non è il modello

```{image} ../figures/aperture/harness.png
:class: pt-apertura only-light
:width: 100%
:alt: Un registro aperto, con le voci spuntate a margine e una matita appoggiata sulle pagine.
```

```{image} ../figures/aperture/harness-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un registro aperto, con le voci spuntate a margine e una matita appoggiata sulle pagine.
```

«Costruisci un clone di `claude.ai`.» La richiesta occupava una riga sola, ma
il lavoro che chiedeva era grande: un sito per conversare con un modello, con
le sue pagine, i suoi pulsanti e l'archivio delle conversazioni. Un lavoro
simile non sarebbe mai entrato in una sola finestra di contesto, cioè nel testo
che un modello riesce a leggere in una volta. In Anthropic l'hanno affidato a
un agente di programmazione: un modello di punta inserito in un ciclo, che gli
permetteva di leggere e scrivere i file del progetto e di lanciare comandi.
Quando la finestra era piena, il ciclo faceva ripartire il lavoro in una
sessione nuova e le passava un riassunto di quello che era successo. Justin
Young, che ha raccontato l'esperimento nel novembre 2025, dice che il modello
era Claude Opus 4.5 ed elenca che cosa è andato storto
{cite}`young2025harnesses`.

L'agente, per cominciare, ha cercato di fare tutto in un colpo: ha esaurito la
finestra a metà di una funzionalità e ha lasciato alla sessione successiva un
lavoro iniziato, senza nemmeno una riga che dicesse fin dove era arrivato. Più
avanti una sessione nuova, ripartita da zero, ha esaminato il progetto, ha
visto che molto lavoro era già stato fatto e lo ha dichiarato concluso. Altre
volte l'agente ha segnato come finite delle funzionalità che aveva controllato
soltanto in parte, con i test del codice o con una richiesta diretta al server,
senza mai usarle come le userebbe una persona davanti allo schermo. Infine
l'agente ha chiuso alcune sessioni lasciando l'applicazione rotta, e la
sessione successiva ha dovuto impiegare il suo tempo per capire che cosa fosse
successo e per rimetterla in funzione.

Il riassunto che passava da una sessione all'altra non bastava a evitare questi
guasti. Lo scriveva il modello stesso, di getto, nel momento in cui la finestra
si riempiva, e decideva da solo che cosa conservare; per questo non sempre la
sessione successiva riceveva istruzioni chiare.

Per rimediare non si è toccato il modello, ma ciò che gli stava attorno. Fra
le altre cose, l'agente ha ricevuto uno strumento in più, con cui provare
l'applicazione dentro un browser come farebbe un utente. Una prima sessione,
con un compito diverso da quello di tutte le altre e un prompt scritto
apposta, ha preparato il lavoro. Ha scritto un comando per avviare
l'applicazione e un elenco di oltre duecento funzionalità da realizzare, tutte
segnate come non ancora funzionanti; ha creato un file in cui ogni sessione
annota che cosa ha fatto, e ha salvato una prima versione del progetto, da cui
comincia la storia delle sue versioni.

Da quel momento ogni sessione ha seguito la stessa sequenza di passi: rileggere
a che punto era il lavoro, scegliere una sola funzionalità fra quelle mancanti,
realizzarla, provarla come farebbe un utente, salvare il lavoro con una
descrizione e aggiornare il file delle annotazioni. Young non dice di aver
ottenuto un clone finito e non dà numeri. Racconta però che le sessioni non
dovevano più indovinare che cosa fosse successo prima di loro, e che gli
strumenti per provare l'applicazione come un utente hanno migliorato nettamente
i risultati.

Questo insieme di file, comandi, controlli e abitudini che circonda il modello
si chiama **harness**. In inglese la parola indica i finimenti del cavallo,
cioè ciò che collega la forza dell'animale al carro e permette di guidarla. Da
decenni, inoltre, chi collauda il software chiama *test harness* l'impianto che
esegue il programma da verificare e ne raccoglie gli esiti. Riferito a un
agente, l'harness è tutto ciò che, nel sistema costruito attorno a un modello,
non è il modello stesso.

Il {doc}`loop engineering </IngegneriaLLM/loop-engineering>` elencava i
componenti del ciclo (la sveglia che lo fa partire, la copia dei file su cui
lavora ogni iterazione, i file in cui il ciclo conserva la memoria) e li
riuniva sotto il nome di *scaffolding*, la struttura attorno al modello.
L'harness engineering fa di quella struttura un oggetto da progettare e da
misurare componente per componente. In particolare, mette al centro una domanda
che il loop engineering, parlando della memoria esterna del ciclo, aveva
soltanto sfiorato: che cosa resta, e in quale forma, quando la finestra si
svuota.

Per un agente, un compito lungo si divide in sessioni, e ogni sessione comincia
con una finestra vuota. [Da una sessione all'altra sopravvive soltanto ciò che
è stato scritto fuori dalla finestra]{.pt-matita}: nei file del progetto, nella
cartella in cui git conserva la storia di tutte le sue versioni (il
*repository*) e nei controlli che qualcuno ha preparato.

In questo capitolo il percorso segue i guasti di Young, e a ciascun guasto
corrisponde una sezione. Alla sessione che non sa a che punto è il lavoro
risponde {doc}`il repository come memoria <il-repository-come-memoria>`; al
lavoro tentato tutto in un colpo, la preparazione del {doc}`primo turno
<il-primo-turno>`, con la sua lista delle funzionalità; alla sessione che lascia
il progetto in disordine, il {doc}`passaggio di consegne
<passaggio-di-consegne>`; alla vittoria dichiarata e al «fatto» senza prova,
{doc}`il collaudo <finito-vuol-dire-collaudato>`. Uno dei rimedi di Young era
uno strumento in più, e anche {doc}`gli strumenti <gli-strumenti>` vanno
progettati: bisogna decidere che cosa l'agente può chiedere, che cosa riceve in
risposta e fin dove possono arrivare le conseguenze di un errore.

Restano poi gli argomenti che nessun guasto, da solo, mette in luce. Il primo è
che cosa succede a un sistema che lavora {doc}`quando nessuno guarda
<quando-nessuno-guarda>`; il secondo è quanto costa e quanto dura un compito,
cioè il suo {doc}`conto <il-conto>`. Seguono il modo di progettare un lavoro che
ha bisogno di più di un ciclo, con una mappa di passi collegati da frecce che si
chiama {doc}`grafo <dal-ciclo-al-grafo>`, e il caso in cui a scrivere e a
provare l'harness è un altro programma, che lo {doc}`riscrive
<l-harness-che-si-riscrive>`.

## Che cosa c'è attorno al modello

Secondo la funzione che svolgono, le parti di un harness si dividono in cinque
sottosistemi. Le **istruzioni** sono i file che il modello legge all'inizio di
ogni sessione; il più comune si chiama `AGENTS.md`, e in alcuni agenti
`CLAUDE.md`. Gli **strumenti** sono le operazioni che il modello può chiedere di
eseguire al programma che lo ospita, insieme alle regole che stabiliscono quali
può chiedere da solo e quali soltanto con un permesso. L’**ambiente** è lo
spazio di lavoro in cui le azioni hanno effetto: la macchina, il progetto con
le librerie da cui dipende, l'applicazione avviata. Spesso l'ambiente si
ricostruisce a ogni sessione, e in quel caso a sopravvivere è la procedura
scritta per ricostruirlo. Lo **stato** è ciò che si scrive apposta per la
sessione successiva: un file di avanzamento, l'elenco delle funzionalità, la
storia delle versioni. La **verifica**, infine, è l'insieme dei controlli che
stabiliscono se una cosa è fatta.

A tenere insieme i sottosistemi c'è il ciclo, che il loop engineering ha già
progettato. È il ciclo che a ogni passo monta il contesto, trasmette agli
strumenti le richieste del modello e ne raccoglie gli esiti.

L’{doc}`anatomia di un agente </Agenti/overview>` divideva un agente in quattro
parti (modello, strumenti, ciclo di controllo, memoria), con l'ambiente
attorno: era la descrizione di un agente al lavoro. I cinque sottosistemi
seguono un criterio diverso, perché considerano anche ciò che esiste quando
nessun agente è in esecuzione. La memoria a lungo termine dell'anatomia
corrisponde qui allo stato. La memoria a breve termine, cioè la finestra, non è
un sottosistema, ma il foglio su cui il ciclo scrive a ogni passo. Le
istruzioni e la verifica sono le due parti che l'anatomia non
nominava.

```{figure} ../figures/harness-anatomia.svg
:name: fig-harness-anatomia
:alt: "Al centro un riquadro tratteggiato, la finestra di contesto, che dura una sessione; dentro, il modello che la legge, con i pesi congelati. Attorno, cinque riquadri pieni che restano: in alto le istruzioni (AGENTS.md e la cartella docs), a sinistra lo stato (avanzamento, funzionalità, storia git), a destra gli strumenti (catalogo e permessi), in basso a destra l'ambiente (macchina, dipendenze, applicazione avviabile), in basso a sinistra la verifica (test, linter, collaudo da utente). Le frecce chiudono il ciclo: istruzioni e stato entrano nella finestra a inizio sessione, le richieste del modello passano agli strumenti, gli strumenti hanno effetto sull'ambiente, gli esiti tornano nella finestra, l'ambiente passa alla verifica le cose da controllare, e la verifica scrive «fatto» nello stato."
:width: 92%

L'anatomia di un harness. Il tratteggio segna ciò che dura una sessione, la
finestra di contesto; il modello che la legge e i cinque riquadri pieni
restano quando la sessione finisce, ed è da loro che la sessione dopo riparte.
```

Nella {numref}`fig-harness-anatomia` si riconoscono già i guasti
dell'esperimento di Young. Le frecce che entrano nella finestra rappresentano
ciò che la sessione successiva riceve: se le istruzioni sono confuse, o se lo
stato non dice a che punto era il lavoro, il modello deve indovinare da dove
ripartire.

La freccia che va dalla verifica allo stato è quella che dovrebbe scrivere
«fatto». Nell'harness di Young era l'agente stesso a scrivere quel segno, ma
soltanto dopo aver provato la funzionalità come un utente: a proteggere dalla
vittoria dichiarata era dunque l'obbligo della prova, non chi scriveva il
segno. Affidare il segno a un controllo diverso dal modello, come prevede il
cancello del loop engineering, è la versione più robusta della stessa idea.

`````{tab} Elementare

Torna nella bottega in cui ogni mattina siede al banco un artigiano che non
ricorda niente del giorno prima: ha le stesse mani dell'artigiano di ieri, ma
non la sua memoria. L'artigiano è il modello. Tutto il resto della bottega è
l'harness, e lo riconosci da un fatto: la sera, quando l'artigiano se ne va,
rimane al suo posto.

Rimane il cartello accanto alla porta, che chi arriva al mattino legge prima di
toccare qualunque cosa: dice che cosa si fabbrica in quella bottega, dove si
trova ogni cosa e quali sono le tre regole da non violare mai. Il cartello
rappresenta le istruzioni. Sulla parete restano gli attrezzi, ciascuno appeso
al suo gancio, e accanto un foglio che indica quali l'artigiano può prendere
da solo e per quali deve chiedere il permesso: sono gli strumenti, con i loro
permessi. Restano anche il banco, il legno in magazzino e la corrente che
arriva alle macchine, cioè l'ambiente, il luogo in cui il lavoro si svolge
davvero.

Rimangono poi il registro e il foglio dell'ordine, con una spunta accanto alle
voci già eseguite: sono lo stato. Rimane infine la dima, la sagoma su cui si
appoggia ogni pezzo prima di dichiararlo finito: è la verifica. A tenere
insieme tutto questo c'è il capobottega, che ogni mattina mette davanti
all'artigiano il cartello e la pagina giusta del registro, gli passa gli
attrezzi che chiede e prova sulla dima ogni pezzo finito.

Metti ora lo stesso artigiano in due botteghe diverse. Nella prima il cartello
non c'è, gli attrezzi sono ammucchiati, il registro è vuoto e nessuno controlla
il lavoro: l'artigiano lavora con le stesse mani, ma a sera ti ritrovi con tre
pezzi cominciati e nessuno finito. Nella seconda bottega lo stesso artigiano
consegna il pezzo giusto. [Le mani erano le stesse: a cambiare è stata la
bottega]{.pt-matita}.

Attento però a come fai il confronto. Qualcuno l'ha fatto davvero:
lo stesso modello ha lavorato venti minuti in una bottega spoglia e sei ore in
una bottega attrezzata, e la seconda ha consegnato un gioco che funzionava,
mentre la prima no. Ma nella seconda bottega il lavoro era durato diciotto
volte di più ed era costato più di venti volte tanto: per questo non sai quanta
parte del risultato sia merito della bottega e quanta del tempo e dei soldi in
più.

La bottega non dà all'artigiano un'abilità che non ha: se non sa usare lo
scalpello, nessun cartello glielo insegnerà. La dima può soltanto scartare i
pezzi storti e farli rifare; è già molto, ma ha un suo costo.

Quando assumi artigiani più bravi, alcune precauzioni non servono più: la prova
sulla dima, che prima si faceva su ogni pezzo, diventa un'unica prova a fine
lavoro. Altre volte, invece, con artigiani nuovi serve una precauzione a cui
prima non avevi pensato. Ogni cosa appesa al muro dice che cosa si pensava che
l'artigiano non sapesse fare da solo, e per questo, quando l'artigiano cambia,
conviene riesaminarla.

`````

`````{tab} Superiore

Siano $\theta$ il vettore dei pesi, che resta congelato, e $x$ il compito.
Definiamo un sistema ad agente come la coppia $(\theta, H)$, dove l'harness $H$
comprende tutto il resto: le istruzioni $I$; il catalogo degli strumenti
$\mathcal{T}$, con le sue regole di permesso; la procedura che ricostruisce
l'ambiente, da cui si ottiene lo stato iniziale $E_{k,1}$ di ogni sessione; lo
stato persistente iniziale $M_0$; i controlli di verifica $V$; il codice del
ciclo che collega questi elementi. Nella sessione $k$, al passo $t$, il ciclo
monta il contesto, campiona un'azione e la esegue se è permessa:

$$
\begin{aligned}
C_{k,t} &= \mathrm{monta}\big(I,\, \mathcal{T},\, M_k,\, x,\,
a_{k,1:t-1},\, o_{k,1:t-1}\big), \qquad
a_{k,t} \sim P_\theta(\,\cdot \mid C_{k,t}), \\
(o_{k,t},\, E_{k,t+1}) &=
\begin{cases}
\mathrm{esegui}(E_{k,t},\, a_{k,t}) & \text{se } a_{k,t} \text{ è permessa}, \\
(\text{rifiuto},\, E_{k,t}) & \text{altrimenti},
\end{cases}
\end{aligned}
$$

dove $a_{k,1:t-1}$ e $o_{k,1:t-1}$ sono le azioni e le osservazioni già
raccolte nella sessione. Si noti che un'azione vietata non resta senza esito:
il rifiuto rientra nel contesto come osservazione. Il permesso si valuta sulla
chiamata, cioè sullo strumento insieme ai suoi argomenti, e non sul solo
strumento. Quando la finestra si riempie, è $\mathrm{monta}$ a comprimere la
cronologia in un riassunto, con l'operazione detta compattazione.

La politica del sistema è quindi $\pi_{\theta,H}(a \mid x, M_k,
\text{storia}) = P_\theta(a \mid \mathrm{monta}(\dots))$, composta con il
filtro dei permessi: è la stessa distribuzione del modello, condizionata da ciò
che $H$ le sottopone.

Alla fine della sessione lo stato si aggiorna con le modifiche $D_k$ che
superano la verifica: $M_{k+1} = \mathrm{scrivi}(M_k, D_k)$ con $V(D_k) = 1$.
La verifica $V$ può essere un predicato deterministico, come una suite di test
o un controllo dei tipi, oppure un giudice che è a sua volta una chiamata a un
modello. Nel secondo caso il giudice sbaglia nei due versi, approvando
modifiche errate e respingendo modifiche corrette, e i suoi errori vanno
misurati, nell'uno e nell'altro verso, come quelli di qualunque classificatore.

Il contesto $C$ si perde alla fine della sessione, mentre $I$, $\mathcal{T}$,
$V$, $M$ e la procedura che ricostruisce l'ambiente sopravvivono. Nei {doc}`tre
cerchi </IngegneriaLLM/overview>` il ciclo calcola $(C_{t+1}, M_{t+1}) = g(C_t,
M_t, o_t)$ passo per passo. Qui le scale sono due, il passo all'interno della
sessione e la sessione all'interno del compito, e l'harness comprende sia il
codice che calcola $g$ sia gli oggetti su cui questo codice lavora, compresi
quelli che passano da una sessione all'altra.

Ne segue che un banco di prova misura sempre una coppia. La {doc}`sezione sulle
architetture degli agenti </Agenti/architetture-e-valutazione>` descrive
l'esperimento in cui cambia il modello: lo stesso ciclo minimo, con $H$ fissato
a grandi linee (le misure usano versioni diverse dello stesso agente minimo) e
con $\theta$ che cambia, nel 2025 correggeva dal 9% al 74% di cinquecento
segnalazioni ripulite di SWE-bench, a seconda del modello. Vale la riserva
sulla contaminazione discussa in quella sezione.

L'esperimento inverso, con $\theta$ fissato e $H$ che cambia, è il campo
proprio dell'harness engineering, ed è più difficile da condurre in modo pulito
di quanto sembri. Ad esempio, Rajasekaran descrive lo stesso modello, con lo
stesso prompt, chiamato a costruire un gioco: in un'esecuzione singola da 20
minuti e circa 9 dollari il gioco non funzionava, in un harness a tre agenti da
6 ore e circa 200 dollari funzionava {cite}`rajasekaran2026harness`. Insieme
all'harness, però, cambiano anche il costo, cresciuto di più di venti volte, e
il tempo, cresciuto di diciotto; inoltre la prova è una sola, e il giudizio
«funzionava» è dell'autore. Il confronto mostra che con quell'harness il
compito è riuscito, ma non quanta parte dell'esito si debba a $H$ e quanta al
budget.

Una ragione più profonda impedisce di separare del tutto i due fattori. I
fornitori addestrano i propri modelli sugli strumenti del proprio
harness, e di conseguenza un confronto a $H$ fissato favorisce il modello
addestrato per quell’$H$.

[$H$ non aggiunge capacità a $\theta$: le aggiunge al sistema]{.pt-matita}.
Nessuna istruzione insegna al modello ciò che non sa. Consideriamo però un
controllo che respinge il lavoro sbagliato più spesso di quello giusto, e
supponiamo che il lavoro si possa rifare e che i tentativi non siano del tutto
correlati: un controllo del genere alza il tasso di successo di qualunque
modello che riesca con una probabilità compresa fra zero e uno. Ogni componente
di $H$ codifica un'ipotesi su che cosa il modello non sa fare da solo, e il suo
valore dipende da $\theta$.

Rajasekaran ne descrive due casi. Il primo è il valutatore separato: giustifica
il suo costo finché il compito va oltre ciò che il modello fa da solo in modo
affidabile, e con un modello più recente l'autore lo ha ridotto a un solo
controllo a fine lavoro. Il secondo è la ripartenza da capo con una
finestra nuova, che era indispensabile con Claude Sonnet 4.5 (fine settembre
2025) ed è stata tolta con Claude Opus 4.5: questo modello, di per sé, non
chiudeva quasi più il lavoro in fretta all'avvicinarsi del limite della
finestra. In nessuno dei due casi si tratta di un'ablazione misurata: c'è un
cambio di modello, e un componente tolto perché non serviva più.

`````

## Quando l'agente sbaglia, che cosa manca

Alla fine dell'agosto 2025 un piccolo gruppo di OpenAI ha aperto un repository
vuoto con una regola sola: nessuna riga di codice scritta a mano. Cinque mesi
dopo il progetto contava circa un milione di righe, tutte scritte da un agente,
Codex: il codice dell'applicazione, i test, la configurazione dei controlli
automatici e la documentazione. Le richieste di modifica aperte e integrate
erano circa millecinquecento, e a guidare il lavoro c'erano tre ingegneri,
diventati poi sette. Ryan Lopopolo, che ha raccontato l'esperienza nel febbraio
2026, scrive che all'inizio il lavoro procedeva più lentamente del previsto, ma
non perché il modello non ne fosse capace. La causa stava altrove: l'ambiente
era descritto in modo troppo sommario, e all'agente mancavano gli strumenti e
la struttura per avvicinarsi a un obiettivo grande {cite}`lopopolo2026harness`.

Quando qualcosa falliva, il rimedio non era quasi mai chiedere all'agente di
impegnarsi di più. Il gruppo cercava invece di capire quale capacità gli
mancasse e di fornirgliela in una forma che l'agente potesse leggere: un
documento, uno strumento, un messaggio d'errore che spiega che cosa fare. Allo
stesso
tempo cercava di renderla impossibile da ignorare, per esempio con un controllo
che ferma il lavoro quando una regola non è rispettata. Si tratta però del
resoconto di un progetto interno, e Lopopolo stesso avverte che la capacità
dell'agente di portare a termine da solo una funzionalità dipende dalla
struttura di quel repository: non va considerata generalizzabile senza un
investimento simile.

In questo consiste il procedimento diagnostico dell'harness engineering. Un
fallimento si attribuisce a uno dei cinque sottosistemi: l'istruzione che
mancava, lo strumento che non c'era, l'ambiente che non partiva, lo stato che
non diceva a che punto era il lavoro, il controllo che non ha fermato l'errore.
Poi si ripara quel sottosistema e si riprova. [Cambiare modello resta
un’ipotesi, ma si considera per ultima]{.pt-matita}, perché è l'unica che non
dice niente su che cosa mancasse: la si prende in esame quando nessuna
riparazione dell'harness basta.

Il procedimento ha però un altro lato, che si dimentica più spesso: ogni
componente aggiunto ha un costo. È testo da leggere a ogni sessione, cioè
token e tempo, ed è materiale da tenere aggiornato. Per questo un harness
cresciuto per accumulo va sfoltito con lo stesso metodo con cui è cresciuto,
togliendo un componente e osservando che cosa succede.

`````{tab} Elementare

Quando un pezzo esce storto, tu, che sei il proprietario della bottega, non
cominci cambiando artigiano: prima ti chiedi che cosa mancasse. Le istruzioni
del cartello erano poco chiare? Mancava lo scalpello giusto? Il banco ballava?
Nessuno aveva scritto sul registro che quel pezzo era rimasto a metà? Nessuno
ha provato il pezzo sulla dima? Ripari la cosa che mancava e fai rifare il
pezzo. Cambi artigiano soltanto quando hai riparato tutto e il pezzo continua a
uscire storto.

C'è poi la domanda opposta: la prova sulla dima serve ancora, o è soltanto
tempo perso? Per saperlo, per due settimane salti la prova su metà dei lavori,
e alla fine conti i pezzi sbagliati in ciascuna delle due metà. In questo
confronto ti aspettano tre trappole. La prima riguarda il numero dei pezzi: se
in ogni metà hai fatto cinque pezzi e uno è venuto storto, non hai imparato
niente, perché con così pochi pezzi la differenza può essere dovuta al caso, e
ne servono centinaia.

La seconda trappola si presenta quando i controlli sono due: la dima al banco e
un'occhiata del capobottega prima della consegna. Se li togli uno alla volta
non vedi nessuna differenza, perché ogni volta l'altro controllo ferma i pezzi
storti; se li togli insieme, i pezzi storti escono. Togliendoli soltanto uno
alla volta concluderesti che nessuno dei due serve, cioè la cosa sbagliata. Se
i controlli si coprono a vicenda, ne tieni uno solo, il meno costoso.

L'ultima trappola riguarda il tipo di lavoro: se in quelle due settimane sono
arrivati solo lavori facili, la dima non aveva niente da fermare, e non sai che
cosa succede nei giorni difficili.

Allo stesso modo si mette alla prova anche il cartello. Se è lungo come un
manuale e l'artigiano lo legge tutto ogni mattina, gli porta via mezz'ora al
giorno; e l'artigiano lo segue alla lettera, comprese le righe che non servono,
perdendo altro tempo per fare quello che dicono. Se togli metà delle righe e i
pezzi escono uguali, in quella bottega quelle righe erano soltanto un costo.
Chiediti però perché non servivano: se ripetevano ciò che è già scritto nel
manuale che sta sul banco, in una bottega senza quel manuale sarebbero servite.
E quando assumi artigiani più bravi, tutte queste prove si rifanno da capo.

`````

`````{tab} Superiore

Sia $s(\theta, H)$ il tasso di successo vero della coppia su una batteria
fissata di compiti $\mathcal{B}$, cioè la media sui compiti della probabilità
di successo, e sia $\hat{s}$ la sua stima ottenuta con $n$ esecuzioni per
compito. Definiamo il **valore marginale** di un componente $h \in H$ come

$$
\Delta s_h = s(\theta, H) - s(\theta, H \setminus \{h\}),
$$

dove togliere $h$ vuol dire sostituirlo con il suo elemento neutro: istruzioni
vuote, un controllo che approva sempre, un catalogo ridotto. L’**ablazione**
(*ablation*) stima questo valore togliendo un componente alla volta. Diverse
cautele ne limitano la portata.

- *Stima e appaiamento.* La stima $\hat{s}$ è una proporzione calcolata su
  esecuzioni stocastiche, e $\Delta\hat{s}_h$ è una differenza di due
  proporzioni. Su campioni indipendenti la varianza della differenza è la somma
  delle due varianze. A varianze uguali, quindi, l'ampiezza dell'intervallo
  cresce di un fattore $\sqrt{2}$ rispetto a quella del tasso singolo stimato
  con lo stesso numero di esecuzioni. Per ottenere lo stesso margine, il numero
  di esecuzioni di ciascuna configurazione raddoppia rispetto a quello che
  serve per il tasso singolo, che la {doc}`valutazione degli
  agenti </Agenti/architetture-e-valutazione>` dimensiona con l'intervallo di
  Wilson. Sulla stessa batteria, però, il confronto è appaiato, e va trattato
  come tale: con il test di McNemar sui compiti discordanti, se ogni compito si
  esegue una volta sola, o con un bootstrap per compito, se le esecuzioni sono
  più d'una. Infine, se la stima deve valere per la distribuzione da cui
  provengono i compiti, e non per la sola batteria fissata, le esecuzioni
  ripetute dello stesso compito sono correlate: la numerosità che conta è
  allora $|\mathcal{B}|$, e non $n\,|\mathcal{B}|$.
- *Interazioni.* Il valore marginale $\Delta s$ non è additivo. Se due
  componenti $h_1, h_2$ intercettano lo stesso difetto, si ha $\Delta s_{h_1}
  \approx \Delta s_{h_2} \approx 0$, mentre la differenza $s(\theta, H) -
  s(\theta, H \setminus \{h_1, h_2\})$ può essere grande. L'ablazione di un
  componente per volta dichiara così superfluo ciò che è soltanto coperto da un
  altro componente.
- *Copertura.* Il valore $\Delta s_h$ dipende da $\mathcal{B}$: se un
  componente protegge da un guasto assente nella batteria, riceve
  $\Delta s_h \approx 0$, pur restando indispensabile dove quel guasto si
  presenta.
- *Adattamento alla batteria.* Il procedimento diagnostico esamina i
  fallimenti e ripara l'harness. Se lo si applica sulla stessa $\mathcal{B}$
  su cui poi si misura, $s$ e $\Delta s$ sono stime ottimistiche, come l'errore
  di addestramento di un modello: serve quindi una batteria tenuta da parte.
  Un'ablazione su molti componenti, poi, moltiplica i confronti, e con essi il
  rischio di trovare per caso un effetto che non esiste.

In definitiva l'ablazione misura un valore marginale su $\mathcal{B}$, e non
individua il collo di bottiglia. Per trovarlo bisogna attribuire i fallimenti
alle loro cause, esaminando le tracce delle esecuzioni non riuscite, e questa
attribuzione è a sua volta un giudizio fallibile.

Ogni componente ha anche un costo. Poiché $\Delta s_h$ è una differenza di
probabilità, non si confronta con un costo in token o in tempo senza un cambio
di unità: la grandezza adatta è il costo per compito risolto, $c(H)/s(H)$.

Il caso misurato più istruttivo riguarda proprio le istruzioni. Gloaguen e
colleghi hanno confrontato quattro agenti di programmazione con e senza un file
di contesto del repository {cite}`gloaguen2026agentsmd`. Con i file scritti da
un modello la quota di problemi risolti è cambiata di $-0{,}5$ e $-2$ punti
percentuali nei due insiemi di prova, differenze non distinguibili dallo zero,
mentre il costo d'inferenza è salito in media del 20% e del 23%. Con i file
scritti dagli sviluppatori la quota è salita in media di $2{,}4$ punti, anche
qui senza significatività, e il costo del 19%. Secondo questa misura il costo
per problema risolto sale in tutti e tre i casi.

Lo stesso lavoro, però, mostra perché le cautele dell'ablazione servono. Quando
dal repository si toglie ogni altra documentazione, i file generati da un
modello migliorano il successo in media di $2{,}7$ punti: erano ridondanti
rispetto alla documentazione già presente, cioè il loro effetto quasi nullo era
dovuto a un'interazione, e non al fatto che fossero inutili. Inoltre l'effetto
dei file scritti dagli sviluppatori cambia segno da un modello all'altro, da
circa $-3$ a circa $+8$ punti. Il valore $\Delta s_h$ è dunque funzione di
$\theta$, e a ogni cambio di modello la misura va rifatta.

Quanto all'efficienza, un'altra misura trova invece che il file di contesto
riduce i tempi; la {doc}`sezione sul repository come memoria
<il-repository-come-memoria>` mette i due risultati uno accanto all'altro.

Rajasekaran riassume la disciplina in una convinzione personale, che non viene
da una misura: quando i modelli migliorano, lo spazio delle combinazioni
interessanti di un harness non si restringe, ma si sposta
{cite}`rajasekaran2026harness`.

`````

Detto così, l'harness potrebbe sembrare un altro nome del ciclo, e in parte lo
è: il ciclo del loop engineering conservava già una memoria esterna e
verificava il lavoro finito. L'harness engineering sposta l'attenzione dal
ciclo agli oggetti su cui il ciclo opera, cioè le istruzioni, gli strumenti,
l'ambiente, lo stato e la verifica, e li tratta come componenti da progettare e
da misurare uno per uno.

Il ciclo e questi oggetti, tuttavia, si guastano in modi diversi. Un ciclo con
un buon controllo finale e un limite ai tentativi, se viene lanciato in un
repository che non dice dove si era arrivati, ripete a ogni avvio la stessa
esplorazione, e ogni volta consuma di nuovo gli stessi token.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L'harness è tutto ciò che sta attorno al modello: il cartello con le
  istruzioni, gli attrezzi con i loro permessi, il banco su cui si lavora, il
  registro con il lavoro già fatto, la dima che dice se un pezzo è finito. Il
  modello è l'artigiano che ogni mattina arriva senza ricordi, mentre la
  bottega resta.
- Un lavoro lungo si divide in sessioni, e ogni sessione riparte con la
  memoria vuota: da una sessione all'altra sopravvive soltanto ciò che è stato
  scritto fuori, nei file del progetto e nella sua storia.
- Lo stesso modello, in due harness diversi, fa due lavori diversi; per
  confrontarli onestamente, però, bisogna dare a tutti e due lo stesso tempo e
  la stessa spesa.
- Quando l'agente sbaglia, la prima domanda è che cosa gli mancasse:
  un'istruzione, uno strumento, un ambiente che parte, il segno di dove si
  era arrivati, un controllo. Il modello si cambia soltanto quando
  nessuna riparazione basta.
- Ogni componente dell'harness ha un costo, e rivela che cosa si pensava che il
  modello non sapesse fare. Per sapere se serve si prova a toglierlo, su molti
  lavori e anche su quelli difficili, togliendo insieme i controlli che si
  coprono a vicenda; la prova si rifà quando il modello cambia.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un sistema ad agente è una coppia $(\theta, H)$, dove l'harness $H$ è tutto
  ciò che sta fuori dai pesi: istruzioni, catalogo con i permessi, procedura
  che ricostruisce l'ambiente, stato persistente, verifica e ciclo che calcola
  $g$ su due scale, il passo e la sessione. Il contesto si perde alla fine
  della sessione; il resto sopravvive, ed è da lì che riparte la sessione
  successiva.
- La politica eseguita è $\pi_{\theta,H}$: un banco di prova misura quindi
  sempre una coppia, e i due fattori non si separano del tutto. I confronti a
  $\theta$ fissato e $H$ variabile vanno condotti a parità di budget,
  altrimenti attribuiscono all'harness l'effetto del tempo e del costo.
- $H$ non aggiunge capacità a $\theta$, ma al sistema. Ogni componente
  codifica un'ipotesi su che cosa il modello non sa fare da solo, e il suo
  valore cambia con $\theta$ {cite}`rajasekaran2026harness`.
- Il procedimento diagnostico attribuisce un fallimento a un sottosistema e
  interviene su quel sottosistema {cite}`lopopolo2026harness`. L'ablazione
  stima $\Delta s_h = s(\theta, H) - s(\theta, H \setminus \{h\})$ su una
  batteria fissata, con confronti appaiati, e deve tenere conto delle
  interazioni fra componenti ridondanti, della copertura della batteria e
  dell'adattamento alla batteria stessa. Misura un valore marginale, non il
  collo di bottiglia.
- Il bilancio si fa sul costo per compito risolto. I file di contesto non hanno
  cambiato in modo significativo il successo e hanno alzato il costo in media
  del 19%, se scritti dagli sviluppatori, e del 20% e del 23% nei due insiemi
  di prova, se scritti da un modello; questi ultimi erano però ridondanti
  rispetto alla documentazione esistente, e l'effetto dei file cambia segno da
  un modello all'altro {cite}`gloaguen2026agentsmd`.
```

`````
