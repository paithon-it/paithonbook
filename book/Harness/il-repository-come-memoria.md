---
titolo_ricerca: "Harness: il repository come memoria dell'agente"
descrizione: "Perché un agente di programmazione ha bisogno che istruzioni e
  decisioni stiano nel repository: un indice invece di un manuale, e come
  tenerlo vero."
---
# Il repository come memoria: istruzioni e fonte di verità

Un ingegnere entra il lunedì in una squadra che lavora da mesi allo stesso
progetto, e ha davanti soltanto il codice. Non era presente alla riunione in cui
si è deciso di non usare una certa libreria, non ha letto la conversazione in
cui si è stabilito che ogni modifica deve superare una certa batteria di test, e
non sa che il database di prova si azzera ogni notte. Un buon collega lo
affianca per una settimana, e alla fine l'ingegnere conosce tutte queste cose.
A un agente manca quella settimana: per lui ogni sessione è il primo lunedì.

Ryan Lopopolo, che ha raccontato il progetto di OpenAI scritto interamente da un
agente, descrive la situazione dal punto di vista dell'agente stesso: ciò a cui
non può accedere nel contesto mentre lavora, di fatto, non esiste
{cite}`lopopolo2026harness`. Le decisioni prese in un documento condiviso, in
una chat o soltanto nella testa di qualcuno, per l'agente non ci sono, proprio
come non ci sarebbero per una persona entrata in squadra tre mesi dopo. Per lui
esistono il codice e i file di testo del repository, con la loro storia. [Il
repository diventa allora la fonte di verità del progetto]{.pt-matita}, e tutto
ciò che serve per lavorarci (che cosa si sta costruendo, come è organizzato,
come si avvia, come si controlla, a che punto è il lavoro) va scritto lì dentro.

## Ciò che l'agente non vede non esiste

Un agente che lavora su un progetto riceve informazioni da tre canali: le
istruzioni che il ciclo inserisce nel contesto all'inizio della sessione, i file
che l'agente legge con i suoi strumenti e gli esiti dei comandi che esegue. A
questi si aggiunge ciò che il modello ha imparato durante l'addestramento, che
basta per le scelte che farebbe qualunque programmatore ma non dice niente sulle
abitudini di quel particolare progetto. Tutto il resto l'agente deve
ricostruirlo, cioè indovinarlo, e deve indovinarlo di nuovo a ogni sessione,
perché la finestra di contesto della sessione precedente non c'è più.

Da qui viene una verifica che richiede cinque minuti ed è molto istruttiva, la
**prova della sessione nuova**. Si apre una sessione che non sa niente del
progetto e le si chiede di rispondere a cinque domande guardando soltanto il
repository: che cos'è questo sistema, come è organizzato, come si avvia, come si
controlla che funzioni, a che punto è il lavoro. Di solito a ciascuna domanda
risponde un oggetto preciso, nello stesso ordine: il file d'istruzioni e il file
di presentazione (il `README`); un documento che descrive come le parti del
programma stanno insieme (l'architettura); uno script che prepara e avvia
l'ambiente; i comandi dei test; il file di avanzamento, con la storia delle
versioni. Una domanda che resta senza risposta indica un punto in cui ogni
sessione dovrà indovinare, e non sempre indovinerà allo stesso modo.

`````{tab} Elementare

Il martedì passi in bottega e avverti a voce l'artigiano di turno che quel legno
di noce si scheggia, e che va tagliato nell'altro verso. L'artigiano ringrazia,
taglia nel verso giusto e la sera se ne va. Il mercoledì al banco siede
l'artigiano del mercoledì: sa lavorare esattamente come quello di martedì, ma
non ha la sua memoria. Il tuo avvertimento non l'ha mai sentito, e per lui non
esiste. Esiste soltanto ciò che trova scritto in bottega (sul cartello, sul
registro, nelle schede dei cassetti), più quello che ogni falegname sa già per
mestiere. [L'avvertimento dato a voce è andato perduto con la giornata di
martedì]{.pt-matita}.

Entrando, il nuovo arrivato cerca cinque informazioni: che cosa si fabbrica in
quella bottega, dove si trova ogni cosa, come si accendono le macchine, come si
controlla un pezzo e fin dove è arrivato il lavoro del giorno prima. Se una
delle cinque non è scritta da nessuna parte, deve indovinarla; e il giorno dopo
un altro artigiano dovrà indovinarla di nuovo.

Indovinare ogni mattina la stessa cosa è più rischioso di quanto sembri.
Supponiamo che nessuno abbia scritto quale colla si usa, e che ogni artigiano,
guardando i barattoli, scelga quella giusta nove volte su dieci. La probabilità
che in dieci mattine di fila tutti scelgano quella giusta è 0,9 alla decima: 0,9
× 0,9 fa 0,81, moltiplicato ancora per 0,9 fa 0,73, poi 0,66, e così via fino a
circa 0,35 alla decima mattina. Le scelte sono tutte giuste, quindi, solo 35
volte su 100. Negli altri casi, che sono quasi due su tre, in almeno una delle
dieci mattine qualcuno usa una colla diversa, e alla fine del lavoro i pezzi
non stanno insieme.

Questo calcolo va corretto in due punti, e le due correzioni portano alla stessa
conclusione: scrivi ciò che è proprio di questa bottega. La prima riguarda la
probabilità di sbagliare, che non è la stessa per tutte le cose. Per quelle che
ogni falegname conosce (come si tiene la sega) il nuovo arrivato sbaglia di
rado, e non serve scriverle; per le abitudini di questa bottega, che nessuno
potrebbe indovinare, sbaglia quasi sempre. La seconda è che gli artigiani si
copiano a vicenda: se un giorno qualcuno usa la colla sbagliata e i pezzi
restano sul banco, l'artigiano del giorno dopo vede quei pezzi e fa lo stesso.
Copiare aiuta a lavorare in modo coerente, ma aiuta altrettanto a ripetere un
errore. Una riga sul cartello, «colla vinilica, mai quella a caldo», porta quel
35 vicino a cento, finché il cartello viene letto e dice il vero.

`````

`````{tab} Superiore

Riprendiamo la notazione dell’{doc}`anatomia dell'harness <overview>`. La
sessione $k$ decide in base a ciò che il ciclo inserisce nel suo contesto
$C_{k,t}$: le istruzioni, il catalogo degli strumenti, lo stato persistente, il
compito, e le azioni e le osservazioni della sessione stessa. I documenti di
`docs/` vi entrano come osservazioni, quando l'agente li apre. Dividiamo la
conoscenza del progetto $\mathcal{K}$ in $\mathcal{K}_{\text{repo}}$, ciò che il
ciclo può portare in $C_{k,t}$, e $\mathcal{K}_{\text{fuori}}$, tutto il resto.
[La politica $\pi_{\theta,H}$ non dipende da
$\mathcal{K}_{\text{fuori}}$]{.pt-matita}. Di conseguenza una decisione $d \in
\mathcal{K}_{\text{fuori}}$ non viene ignorata, ma **ricampionata**: ogni
sessione ne costruisce una propria versione $\hat{d}_k$ a partire da ciò che
vede e da ciò che il modello sa già, perché anche i pesi $\theta$ sono un
canale.

Supponiamo che le $\hat{d}_k$ siano indipendenti, con $P(\hat{d}_k = d) = q$.
Allora la probabilità che $K$ sessioni restino tutte fedeli alla decisione
originale è

$$
P\big(\hat{d}_1 = \dots = \hat{d}_K = d\big) = q^{K},
$$

con, ad esempio, $0{,}9^{10} \approx 0{,}35$. È la stessa moltiplicazione degli
errori che il {doc}`loop engineering </IngegneriaLLM/loop-engineering>`
descrive per i passi di un'iterazione, trasferita dai passi alle sessioni. Il
calcolo poggia però su due ipotesi, che vanno discusse.

La prima è l’*indipendenza*. Una sessione che legge il codice scritto dalle
precedenti tende a imitarne le scelte. Consideriamo allora sessioni scambiabili
e positivamente correlate, e indichiamo con $Q$ la probabilità di fedeltà comune
a tutte le sessioni, che è aleatoria e ha media $q$. La probabilità che tutte
restino fedeli è $\mathbb{E}[Q^K] \ge (\mathbb{E}[Q])^K = q^K$ per la
disuguaglianza di Jensen, quindi $q^K$ è un limite inferiore. La stessa
correlazione, tuttavia, alza la probabilità che tutte le sessioni sbaglino allo
stesso modo, una volta che una scelta sbagliata è entrata nel codice:
l'imitazione non migliora $q$, concentra l'errore.

La seconda ipotesi è che *$q$ sia costante*, mentre in realtà $q$ dipende da
$d$. Per le scelte convenzionali, che il modello ricava dal pre-addestramento e
dal codice, il suo valore è vicino a uno; per quelle idiosincratiche, cioè le
pratiche non standard del progetto, può essere vicino a zero, e per queste $q^K$
crolla. Sono queste le decisioni da scrivere.

Scrivere $d$ in $\mathcal{K}_{\text{repo}}$ porta $q$ vicino a uno, a tre
condizioni: che il documento venga caricato quando serve, che venga seguito e
che resti vero. Le tre condizioni chiariscono il ruolo della prova della
sessione nuova: verifica una condizione necessaria, cioè che le cinque risposte
stiano in $\mathcal{K}_{\text{repo}}$ e si raggiungano a basso costo, ma non
una condizione sufficiente. Un documento, infatti, può esserci e mentire, ed è
il caso peggiore, perché l'agente lo segue.

Il calcolo, d'altra parte, non tiene conto dei meccanismi che intercettano un
errore prima che entri nella storia del repository, cioè la verifica e la
revisione. Tenere questa conoscenza nel repository, e non in un sistema
separato, ha infine una ragione legata alle versioni: una decisione e il codice
che la applica cambiano nello stesso commit, e la storia indica quale versione
della regola valeva per quale versione del codice.

`````

## Un indice, non un manuale

Il primo oggetto che un agente legge è il **file d'istruzioni**, un file di
testo collocato nella cartella principale del repository, che il ciclo inserisce
nel contesto all'inizio di ogni sessione. Il nome più diffuso è `AGENTS.md`, una
convenzione adottata da più programmi; alcuni usano invece un nome proprio,
come `CLAUDE.md`. Spesso i file d'istruzioni sono più d'uno e si sommano: uno
personale, valido in tutti i progetti di chi lo scrive; uno del progetto; e uno
per ogni sottocartella, caricato quando l'agente lavora in quella sottocartella.
Le regole più specifiche arrivano dopo quelle generali e di solito, quando si
contraddicono, prevale la più specifica. Nella {doc}`sezione sul context
engineering </IngegneriaLLM/context-engineering>` il file d'istruzioni compariva
di passaggio, fra le regole di progetto; qui diventa la porta d'ingresso
dell'intero repository.

A ogni errore dell'agente si è tentati di aggiungere una riga a quel file, e
così il file cresce fino a diventare un manuale. La squadra di Lopopolo ha
provato la strada di un file unico e grande, e spiega perché non funziona. [Il
contesto è una risorsa scarsa, e un file enorme toglie spazio al compito, al
codice e ai documenti che servono davvero]{.pt-matita}: l'agente allora perde
di vista un vincolo importante, oppure comincia a seguire quelli sbagliati.
Inoltre, quando le indicazioni sono troppe, nessuna orienta più: se tutto è
«importante», niente lo è, e l'agente finisce per attenersi alla regola che ha
sotto gli occhi invece di cercare quella che serve. Il manuale, poi, invecchia
in fretta e diventa un accumulo di regole scadute: l'agente non sa riconoscere
quelle ancora valide, e le persone smettono di aggiornarlo. Infine un manuale è
un blocco di prosa, e non si presta ai controlli meccanici, quelli che
verificano che cosa copre, se è aggiornato, chi ne è responsabile e se i
rimandi sono ancora validi {cite}`lopopolo2026harness`.

A queste ragioni si aggiunge l'effetto di posizione discusso nella sezione sul
context engineering: un modello usa peggio le informazioni che stanno a metà di
un testo lungo. L'effetto è stato misurato sul recupero di informazioni, con
modelli del 2023 {cite}`liu2024lost`. Sulle regole di un file d'istruzioni non è
stato misurato, e in ogni caso il file sta in testa al contesto; tuttavia è
meglio non fare affidamento su una regola sepolta alla riga cinquecento di un
file di mille righe.

Il rimedio consiste nel trattare il file come un **indice**, e non come un
manuale. Nel repository di Lopopolo `AGENTS.md` è lungo un centinaio di righe e
funziona soprattutto da mappa, con i rimandi alle fonti di verità più
approfondite. Il resto si trova in una cartella `docs/` ordinata, che contiene i
documenti sull'architettura e sul progetto, i piani di lavoro in corso e
conclusi con le decisioni prese, le specifiche del prodotto e i riferimenti. Un
indice di questo tipo dice che cos'è il progetto, quali comandi lo avviano e lo
controllano, quali poche regole non vanno mai violate e dove cercare tutto il
resto, come mostra la {numref}`fig-harness-indice`. Conviene che l'indice
descriva soprattutto i documenti, cioè ciò che dal codice non si ricava:
l'agente, infatti, sa esplorare il codice da solo.

In questo modo l'agente parte da un punto d'ingresso piccolo e stabile, e da lì
impara dove guardare. Nella progettazione delle interfacce il principio si
chiama **divulgazione progressiva** (*progressive disclosure*): si mostra subito
il poco che serve a tutti, e il resto soltanto quando serve. Si tratta però di
una pratica descritta da chi l'ha adottata, e non di un risultato misurato
contro un gruppo di controllo; le misure del 2026 ne mostrano i limiti.

```{figure} ../figures/harness-indice-schedario.svg
:name: fig-harness-indice
:alt: "Due modi di dare le istruzioni a un agente. A sinistra, un manuale: un file unico e lunghissimo, disegnato come una colonna di righe fitte; una riga terracotta a metà della colonna è la regola importante, e una nota dice che lì, a metà, il modello la legge peggio. Tutta la colonna entra nel contesto a ogni sessione. A destra, un indice: un file corto di poche righe che entra sempre nel contesto, con frecce verso quattro schede della cartella docs (architettura, piani, specifiche, riferimenti); soltanto la scheda dei piani, quella che serve al compito del giorno, è evidenziata ed entra nel contesto."
:width: 92%

Due modi di dare le istruzioni a un agente. A sinistra il manuale: entra tutto
nel contesto a ogni sessione, e la regola importante finisce a metà. A destra
l'indice: entra sempre, è corto, e manda alla sola scheda che il compito
chiede.
```

`````{tab} Elementare

All'ingresso della bottega c'è un cartello di una sola pagina. Il cartello dice
che cosa si fabbrica, come si accendono le macchine, come si controlla un pezzo
e quali sono le tre regole da non violare mai; per tutto il resto, indica quale
cassetto aprire. Ogni cassetto ha un'etichetta chiara («incastri», «vernici»,
«ordini in corso») e contiene le sue schede. L'artigiano del mattino legge il
cartello e apre soltanto il cassetto del lavoro di oggi, dove trova tre pagine.
In tutto legge quattro pagine, e il banco resta libero per il disegno del pezzo.

Nella bottega accanto, al posto del cartello, c'è un raccoglitore di sessanta
pagine, e la regola è leggerlo per intero ogni mattina. Leggere sessanta pagine
porta via tutta la mattina, e il raccoglitore aperto sul banco non lascia posto
al disegno. La regola che conta davvero sta a pagina trenta, proprio a metà, e
lì l'attenzione cala, perché di una lettura lunga si ricordano meglio l'inizio e
la fine. Metà delle pagine sono sottolineate in rosso, e quando tutto è
sottolineato niente risalta. Nel raccoglitore ci sono anche regole di tre anni
prima, quando la bottega usava un'altra vernice: l'artigiano non sa che non
valgono più, e le segue.

Il cartello ha però un punto debole: funziona solo se le etichette dei cassetti
sono chiare. Nessuno apre un cassetto con scritto «varie», e la regola che ci
sta dentro, per quell'artigiano, è come se non fosse scritta. All'opposto,
un'etichetta che sembra riguardare qualunque lavoro fa aprire il cassetto anche
quando non serve, e la mattina si allunga. Per le regole che
nessuno deve trascurare, quindi, il cassetto non basta: vanno scritte sul
cartello stesso, in alto. Nel file d'istruzioni di un agente, l'etichetta del
cassetto è la riga che, accanto al nome di ogni documento, dice che cosa
contiene e quando aprirlo.

`````

`````{tab} Superiore

Modelliamo il caricamento dei documenti nel contesto. Sia $L_0$ la lunghezza in
token dell'indice e siano $L_1, \dots, L_m$ quelle dei documenti di `docs/`. Un
file monolitico porta nel contesto, a ogni sessione, $L_0 + \sum_j L_j$ token.
Con la divulgazione progressiva, invece, l'indice entra sempre, mentre il
documento $j$ entra soltanto quando l'agente lo apre. Indichiamo con $p_j$ la
probabilità che il compito richieda il documento $j$, con $r_j$ la probabilità
che l'agente lo apra quando serve (il richiamo dell'instradamento) e con $f_j$
quella che lo apra quando non serve. La probabilità effettiva di caricarlo è
allora $\tilde{p}_j = r_j p_j + f_j (1 - p_j)$, e il numero atteso di token
caricati è

$$
\mathbb{E}[L] = L_0 + \sum_{j=1}^{m} \tilde{p}_j L_j .
$$

Il risparmio rispetto al file monolitico è di $\sum_j (1 - \tilde{p}_j) L_j$
token per sessione. Si noti che questa formula, presa da sola, premia proprio il
guasto da cui bisogna guardarsi: se l'instradamento peggiora, $r_j$ diminuisce,
$\mathbb{E}[L]$ diminuisce con esso e il «risparmio» aumenta. Il calcolo
completo contiene anche un termine di perdita. Siano $C_j$ il danno atteso
quando una regola necessaria non viene caricata, $c_g$ il costo di una
chiamata a uno strumento per aprire un documento e $c_{\text{tok}}$ il costo
di un token nel contesto; l'indice conviene se

$$
c_{\text{tok}} \sum_j (1 - \tilde{p}_j) L_j \;>\;
\sum_j p_j (1 - r_j)\, C_j \;+\; c_g \sum_j \tilde{p}_j .
$$

Le regole il cui mancato caricamento comporta un danno elevato ($C_j$ grande:
una scrittura irreversibile, un vincolo di sicurezza) restano nell'indice
stesso, dove la probabilità di caricamento è uno, e preferibilmente in testa.
Quanto agli ordini di grandezza, un file d'istruzioni lungo occupa qualche
migliaio di token, mentre una singola esecuzione di un agente di programmazione
ne legge in ingresso un numero dell'ordine delle centinaia di migliaia (nel
lavoro di Lulla e colleghi la mediana è di circa 117.000 token, in gran parte
riletti dalla cache {cite}`lulla2026agentsmd`). Il risparmio in token, da solo,
è modesto. Le ragioni più solide a favore dell'indice sono le altre tre
indicate da Lopopolo, cioè l'attenzione che il manuale disperde, il suo
invecchiamento e il fatto che non si presta ai controlli. Sulla controllabilità
dell'indice, in particolare, si regge il lavoro di mantenere vera la memoria
del progetto.

`````

## Che cosa dicono le misure

Le prime misure dell'utilità dei file d'istruzioni risalgono al 2026 e vengono
da due studi. Entrambi osservano agenti che risolvono una richiesta alla volta,
e non lavori distribuiti su molte sessioni, e usano modelli del 2025. Nonostante
questi limiti, i loro risultati dicono qualcosa di meno comodo, e di più utile,
del semplice consiglio di scrivere bene il file.

Gloaguen e colleghi hanno sottoposto quattro agenti di programmazione a compiti
presi da progetti esistenti, in tre condizioni: senza file d'istruzioni (gli
autori lo chiamano file di contesto), con un file scritto da un modello e, nei
progetti che lo avevano, con il file scritto dagli sviluppatori
{cite}`gloaguen2026agentsmd`. I file scritti da un modello hanno modificato di
poco la quota di compiti risolti, abbassandola di mezzo punto e di due punti
percentuali nei due gruppi di prova: differenze così piccole che potrebbero
essere dovute al caso. Il costo di ogni esecuzione, cioè quanto si spende per il
lavoro del modello, è invece aumentato in media del 20% e del 23%, e questo
aumento non è dovuto al caso.

I file scritti dagli sviluppatori hanno alzato la quota di compiti risolti di
2,4 punti in media, un aumento anche questo troppo piccolo per escludere il
caso, e hanno fatto salire il costo in media del 19%, con grandi differenze da
un agente all'altro. In compenso hanno dato risultati migliori dei file scritti
da un modello, ed è l'unica differenza di successo, in tutto lo studio, che il
caso non spiega. Gli agenti seguivano le istruzioni, e proprio per questo
compivano più passi: in particolare eseguivano più test ed esploravano di più
il progetto. Le panoramiche del progetto, cioè la parte che quasi tutte le
guide raccomandano, non erano di aiuto.

Due risultati cambiano l'interpretazione di questi numeri. Il primo riguarda i
progetti da cui veniva tolta ogni altra documentazione: lì il file scritto da un
modello migliorava il successo di 2,7 punti in media, nel gruppo di prova su cui
l'esperimento è stato fatto. In altre parole, il file serve quando non c'è altro
da leggere. Il secondo riguarda la lunghezza: nei file dello studio, che
andavano da poche decine a circa duemila parole, la lunghezza non appariva
legata al successo: in quei dati i file lunghi non facevano sbagliare più di
quelli corti.
La ragione per tenere corto il file sta altrove: ogni riga occupa contesto a
ogni sessione e prima o poi invecchia, e un indice si può controllare, mentre un
manuale no.

Lulla e colleghi hanno misurato un'altra grandezza, il tempo. Hanno usato un
solo agente di programmazione su 124 piccole modifiche prese da dieci progetti,
ed eseguito ogni compito una volta con il file e una senza
{cite}`lulla2026agentsmd`. Con il file il tempo tipico è sceso da 98,6 a 70,3
secondi; come tempo tipico si usa la mediana, cioè il valore che sta a metà
quando i tempi sono messi in ordine. Il testo prodotto dal modello è sceso da
2.925 a 2.440 token, mentre quello letto non è cambiato. Lo studio, però, non
ha misurato se le modifiche fossero corrette. I due studi osservano dunque cose
diverse, il successo e la spesa su compiti più grandi il primo, il tempo su
piccole modifiche il secondo, e non si contraddicono: nessuno dei due dice che
il file aiuti sempre.

Considerate insieme, queste misure non suggeriscono di rinunciare al file.
Dicono che [il file è un componente come gli altri, con un costo che si ripete a
ogni sessione e un beneficio che non è garantito]{.pt-matita}. Il file va
scritto con le cose che l'agente non può ricavare da solo (i comandi, le
pratiche non standard, le regole da non violare), deve evitare le descrizioni
che il codice dà già, e va provato sui compiti reali prima di fidarsi della sua
utilità.

## Tenere vera la memoria

Un indice corto ha un vantaggio che il manuale non ha: si può controllare. Nel
repository di Lopopolo alcuni controlli automatici verificano che la base di
conoscenza sia aggiornata, collegata e strutturata come previsto, mentre un
agente avviato a intervalli regolari cerca i documenti che non descrivono più il
comportamento reale del codice e propone le correzioni
{cite}`lopopolo2026harness`. Una regola dell'indice, poi, funziona meglio se
riporta il motivo per cui esiste, i casi in cui si applica e il momento in cui
smette di valere. Senza il motivo nessuno osa toglierla; senza i casi, la si
applica anche dove non c'entra; senza una scadenza, diventa una di quelle regole
non più valide che l'agente non sa riconoscere.

Il controllo più semplice richiede poche righe di codice. Lavora su un
repository finto, conservato in un dizionario (percorso → contenuto), e cerca
tre guasti tipici di un indice: un documento citato che non esiste più, un
documento che l'indice non cita mai e un comando citato che il progetto non ha.

```python
import re

# Un repository finto: percorso -> contenuto. L'indice cita i documenti e i
# comandi fra apici inversi, come si fa di solito in Markdown.
repo = {
    "AGENTS.md": (
        "# Negozio online\n"
        "Avvio: `make dev`. Controllo: `make check`, poi `make lint`.\n"
        "Mai scrivere sul database di produzione.\n"
        "- dove va il codice nuovo: `docs/architettura.md`\n"
        "- prima di toccare il checkout: `docs/pagamenti.md`\n"
        "- a inizio sessione: `docs/piani/carrello.md`\n"
    ),
    "docs/architettura.md": "Tre strati: dati, servizi, interfaccia.",
    "docs/piani/carrello.md": "Fatto: aggiunta al carrello. Manca: sconti.",
    "docs/sicurezza.md": "Le chiavi dei pagamenti non vanno mai nei file.",
    "Makefile": "dev:\n\tpython app.py\ncheck:\n\tpytest\n",
}

indice = repo["AGENTS.md"]
citati = set(re.findall(r"`(docs/[^`]+)`", indice))
documenti = {p for p in repo if p.startswith("docs/")}
comandi = set(re.findall(r"`make (\w+)`", indice))
bersagli = set(re.findall(r"^(\w+):", repo["Makefile"], re.M))

problemi = {
    "documenti citati ma assenti": sorted(citati - set(repo)),
    "documenti mai citati": sorted(documenti - citati),
    "comandi citati ma assenti": sorted(comandi - bersagli),
}
print("righe dell'indice:", len(indice.splitlines()))
for nome, elenco in problemi.items():
    print(f"{nome}: {elenco}")
print("cancello:", "chiuso" if any(problemi.values()) else "aperto")
```

```text
righe dell'indice: 6
documenti citati ma assenti: ['docs/pagamenti.md']
documenti mai citati: ['docs/sicurezza.md']
comandi citati ma assenti: ['lint']
cancello: chiuso
```

L'indice è corto, sei righe, e contiene tre guasti. Il primo è il
più grave: l'indice manda l'agente a leggere le regole dei pagamenti prima di
modificare il checkout, ma quel documento non esiste più, e l'agente lo cerca,
non lo trova e procede senza. Il secondo guasto è una regola ancora valida che
l'indice non cita: le chiavi dei pagamenti non vanno mai nei file. L'agente
potrebbe comunque trovarla elencando i file, ma la troverà di rado, soprattutto
nella sessione che non sa di doverla cercare. Il terzo guasto
è un comando che l'indice raccomanda e che non esiste, cioè un'istruzione che
fallirà a ogni sessione. Qui «citato» vuol dire citato dall'indice; con più
indici annidati si seguirebbe la catena dei rimandi.

Il programma si limita a stampare i guasti. Un controllo automatico vero
uscirebbe invece con un codice d'errore: lanciato a ogni modifica insieme ai
test, fermerebbe così la modifica che introduce un guasto, come un cancello del
{doc}`loop engineering </IngegneriaLLM/loop-engineering>`. Il cancello, però, ha
un limite preciso. [Controlla che i documenti esistano e si possano raggiungere,
non che dicano il vero]{.pt-matita}: se un documento descrive ancora il codice
lo può stabilire solo chi lo rilegge, una persona o un agente incaricato di
farlo, che a sua volta può sbagliare.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Per un agente esiste soltanto ciò che trova scritto nel progetto, più quello
  che ogni programmatore sa già. Una decisione presa a voce o in una chat deve
  essere indovinata di nuovo a ogni sessione: se ogni sessione la indovina nove
  volte su dieci, in dieci sessioni la indovinano tutte solo 35 volte su 100.
- Vanno scritte soprattutto le abitudini del progetto, quelle che nessuno
  indovinerebbe; e gli errori, una volta entrati nel lavoro, vengono copiati.
  Scrivere funziona finché ciò che è scritto viene letto e resta vero.
- La prova della sessione nuova: guardando solo il progetto, si deve sapere
  che cos'è, com'è organizzato, come si avvia, come si controlla, a che punto
  è il lavoro.
- Il file d'istruzioni (`AGENTS.md`) va scritto come il cartello all'ingresso, e
  non come un raccoglitore: poche righe, le regole da non violare e, per il
  resto, quale cassetto aprire, con etichette chiare.
- Le misure del 2026 non suggeriscono di rinunciare a questi file. Dicono che
  hanno un costo (più passi, più spesa), che a volte fanno finire prima il
  lavoro e che non sempre aiutano a riuscire. Servono soprattutto per ciò che
  l'agente non può capire da solo, si tengono corti perché ogni riga viene letta
  a ogni sessione e prima o poi invecchia, e vanno provati sui lavori veri.
- Un indice corto si può controllare a macchina (ogni documento citato esiste,
  ogni documento è citato, ogni comando esiste), ma il controllo non sa se ciò
  che è scritto è ancora vero: per saperlo bisogna rileggerlo.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La politica non dipende da $\mathcal{K}_{\text{fuori}}$: una decisione non
  scritta viene ricampionata, e con sessioni indipendenti la fedeltà decade come
  $q^K$. Con sessioni positivamente correlate $q^K$ è un limite inferiore, ma
  l'imitazione concentra anche l'errore; infine $q$ dipende da $d$, ed è vicino
  a zero proprio per le pratiche non standard.
- La prova della sessione nuova verifica che le cinque risposte siano nel
  repository: condizione necessaria, non sufficiente, perché un documento può
  mentire {cite}`lopopolo2026harness`.
- Indice contro file monolitico: $\mathbb{E}[L] = L_0 + \sum_j \tilde{p}_j L_j$
  con $\tilde{p}_j = r_j p_j + f_j(1 - p_j)$; il calcolo va completato con la
  perdita attesa delle regole mancate, e le regole con $C_j$ alto restano
  nell'indice. In token il risparmio è modesto: contano l'attenzione,
  l'invecchiamento e la controllabilità.
- Le misure (una richiesta alla volta, modelli del 2025): file generati da un
  modello senza effetto significativo sul successo e con il 20-23% di costo in
  più; file degli sviluppatori +2,4 punti non significativi, costo +19% in
  media, migliori di quelli generati; utili dove manca altra documentazione
  {cite}`gloaguen2026agentsmd`. Sul tempo, mediana da 98,6 a 70,3 secondi e
  token prodotti da 2.925 a 2.440, correttezza non misurata
  {cite}`lulla2026agentsmd`.
- La base di conoscenza si mantiene con controlli meccanici (riferimenti
  esistenti, documenti citati, comandi esistenti) lanciati come un cancello;
  la verità di un documento resta fuori dalla loro portata.
```

`````
